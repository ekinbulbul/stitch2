"""
Aşama C – Skeleton Ordering
Graph tabanlı skeleton sıralama: rastgele piksel kümesini
eğri boyunca sıralı bir path'e dönüştürür.

Bu modül projenin en kritik teknik parçasıdır.
Skeleton ordering olmadan thickness profile analizi güvenilir olmaz.
"""

import numpy as np
import networkx as nx
from utils.config import MIN_BRANCH_LENGTH


def build_skeleton_graph(skel_1px):
    """
    Skeleton piksellerinden NetworkX graph oluştur.
    Her aktif piksel bir node, 8-komşuluk bağlantıları edge olur.
    
    Args:
        skel_1px: uint8 skeleton (0/255)
    
    Returns:
        G: NetworkX Graph
        coord_to_id: dict mapping (y, x) → node_id
    """
    skel = (skel_1px > 0).astype(np.uint8)
    ys, xs = np.where(skel > 0)
    if len(xs) == 0:
        return None, {}

    G = nx.Graph()
    coord_to_id = {}

    for idx, (y, x) in enumerate(zip(ys, xs)):
        coord_to_id[(y, x)] = idx
        G.add_node(idx, pos=(x, y))

    for (y, x), nid in coord_to_id.items():
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if (ny, nx_) in coord_to_id:
                    neighbor_id = coord_to_id[(ny, nx_)]
                    weight = np.sqrt(dy**2 + dx**2)
                    G.add_edge(nid, neighbor_id, weight=weight)

    return G, coord_to_id


def find_graph_endpoints(G):
    """Degree=1 olan uç noktaları bul."""
    return [n for n in G.nodes() if G.degree(n) == 1]


def find_graph_branchpoints(G):
    """Degree>2 olan dallanma noktalarını bul."""
    return [n for n in G.nodes() if G.degree(n) > 2]


def prune_short_branches(G, min_branch_length=None):
    """
    Kısa dallanmaları (spur) budama.
    Endpoint'ten branchpoint'e kadar olan kısa yolları kaldırır.
    
    Bu işlem iteratif olarak yapılır: bir branch kaldırıldığında
    yeni endpoint'ler oluşabilir ve bunlar da kaldırılması gerekebilir.
    
    Args:
        G: NetworkX Graph
        min_branch_length: minimum branch uzunluğu (piksel)
    
    Returns:
        G: budanmış graph
    """
    if min_branch_length is None:
        min_branch_length = MIN_BRANCH_LENGTH

    pruned = True
    while pruned:
        pruned = False
        endpoints = find_graph_endpoints(G)
        branchpoints = set(find_graph_branchpoints(G))

        for ep in endpoints:
            if ep not in G:
                continue

            # Endpoint'ten yürü
            path = [ep]
            current = ep
            length = 0.0
            visited = {ep}

            while True:
                neighbors = [n for n in G.neighbors(current) if n not in visited]
                if len(neighbors) != 1:
                    break
                nxt = neighbors[0]
                length += G[current][nxt].get('weight', 1.0)
                visited.add(nxt)
                path.append(nxt)
                current = nxt
                if current in branchpoints:
                    break

            # Kısa ve branchpoint'e bağlı → kaldır
            if length < min_branch_length and current in branchpoints:
                for node in path[:-1]:
                    G.remove_node(node)
                pruned = True

    return G


def _traverse_loop(G):
    """
    Kapalı döngüyü (hiç endpoint yok) tam tur traverse et.
    Herhangi bir başlangıç noktasından komşuları takip ederek tam turu tamamlar.
    """
    if len(G.nodes()) == 0:
        return []
    start = list(G.nodes())[0]
    path = [start]
    visited = {start}
    current = start
    while True:
        nxt = next((n for n in G.neighbors(current) if n not in visited), None)
        if nxt is None:
            break
        visited.add(nxt)
        path.append(nxt)
        current = nxt
    return path


def _traverse_remaining(G, start, already_visited):
    """
    Henüz ziyaret edilmemiş node'ları start'tan itibaren traverse et.
    Kuyruklu çemberde Dijkstra'nın atladığı döngü parçasını tamamlar.
    """
    visited = set(already_visited)
    path = []
    current = start
    visited.add(current)
    path.append(current)
    while True:
        nxt = next((n for n in G.neighbors(current) if n not in visited), None)
        if nxt is None:
            break
        visited.add(nxt)
        path.append(nxt)
        current = nxt
    return path


def extract_longest_path(G):
    """
    Graph'taki ana omurgayı bul. Üç durumu destekler:
      1. Açık eğri: iki endpoint arası Dijkstra (mevcut davranış)
      2. Kapalı döngü (çember): _traverse_loop ile tam tur
      3. Kuyruklu çember: Dijkstra + eksik döngü parçası _traverse_remaining ile eklenir

    Args:
        G: NetworkX Graph

    Returns:
        list of node_ids: sıralı node listesi
    """
    if len(G.nodes()) == 0:
        return []

    components = list(nx.connected_components(G))
    if not components:
        return []
    largest_cc = max(components, key=len)
    subG = G.subgraph(largest_cc).copy()

    endpoints = find_graph_endpoints(subG)

    # DURUM 1: Kapalı döngü — hiç endpoint yok
    if len(endpoints) == 0:
        return _traverse_loop(subG)

    # DURUM 2 & 3: En uzak iki endpoint arası Dijkstra (double-sweep)
    if len(endpoints) > 20:
        start = endpoints[0]
        lengths = nx.single_source_dijkstra_path_length(subG, start, weight='weight')
        far1 = max(lengths, key=lengths.get)
        lengths2 = nx.single_source_dijkstra_path_length(subG, far1, weight='weight')
        far2 = max(lengths2, key=lengths2.get)
        best_path = nx.dijkstra_path(subG, far1, far2, weight='weight')
    else:
        best_path = []
        best_length = 0
        for i, ep1 in enumerate(endpoints):
            lengths = nx.single_source_dijkstra_path_length(subG, ep1, weight='weight')
            for ep2 in endpoints[i+1:]:
                if ep2 in lengths and lengths[ep2] > best_length:
                    best_length = lengths[ep2]
                    best_path = nx.dijkstra_path(subG, ep1, ep2, weight='weight')

    # Fallback
    if not best_path and len(subG.nodes()) > 0:
        start = list(subG.nodes())[0]
        lengths = nx.single_source_dijkstra_path_length(subG, start, weight='weight')
        far = max(lengths, key=lengths.get)
        best_path = nx.dijkstra_path(subG, start, far, weight='weight')

    # DURUM 3: Kuyruklu çember — path'in kapsamadığı döngü node'ları var mı?
    path_set = set(best_path)
    remaining = set(subG.nodes()) - path_set

    if remaining:
        # Path sonundan geriye doğru remaining'e bağlı junction node'u bul
        for i in range(len(best_path) - 1, -1, -1):
            node = best_path[i]
            loop_entry = next(
                (n for n in subG.neighbors(node) if n in remaining), None)
            if loop_entry is not None:
                loop_segment = _traverse_remaining(subG, loop_entry, path_set)
                best_path = best_path[:i + 1] + loop_segment
                break

    return best_path


def skeleton_to_ordered_path(skel_1px, min_branch_length=None):
    """
    Ana pipeline fonksiyonu: skeleton → ordered (x, y) koordinat listesi.
    
    Sırasıyla:
    1. Graph oluştur
    2. Kısa branch'leri prune et
    3. En uzun yolu (ana omurga) çıkar
    4. Node koordinatlarını ordered array olarak döndür
    
    Args:
        skel_1px: uint8 skeleton (0/255)
        min_branch_length: minimum branch uzunluğu
    
    Returns:
        ordered_points: ndarray shape (N, 2) — (x, y) koordinatlar
        G: işlenmiş graph (debug için)
    """
    G, coord_to_id = build_skeleton_graph(skel_1px)
    if G is None or len(G.nodes()) < 5:
        return np.array([]), G

    G = prune_short_branches(G, min_branch_length)
    path_nodes = extract_longest_path(G)

    if not path_nodes:
        return np.array([]), G

    pos = nx.get_node_attributes(G, 'pos')
    ordered_points = np.array([pos[n] for n in path_nodes], dtype=np.float32)

    return ordered_points, G
