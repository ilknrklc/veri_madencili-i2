"""Create UI-ready cuisine visualizations from existing profile and similarity CSVs.

Uses only the Python standard library so it can run in the project's current
Python environment. Source analysis files are read-only; all output is new.
Run from the project root: python src/visualize_insights.py
"""
from __future__ import print_function

import csv
import json
import math
import os
import statistics
import html

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(ROOT, 'results', 'tables')
OUT = os.path.join(ROOT, 'results', 'visualization')
COSINE_PATH = os.path.join(TABLES, 'similarity_matrix_cosine.csv')
ING_PATH = os.path.join(TABLES, 'cuisine_ingredient_profile.csv')
METHOD_PATH = os.path.join(TABLES, 'cuisine_method_profile.csv')


def read_matrix(path):
    with open(path, 'r', newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f, delimiter=';'))
    names = rows[0][1:]
    data = {}
    for row in rows[1:]:
        data[row[0]] = dict((names[i], float(row[i + 1])) for i in range(len(names)))
    if set(data) != set(names):
        raise ValueError('Similarity matrix row and column labels differ: ' + path)
    return names, data


def read_profile(path):
    with open(path, 'r', newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f, delimiter=';'))
    features = rows[0][1:]
    data = {}
    for row in rows[1:]:
        data[row[0]] = dict((features[i], float(row[i + 1])) for i in range(len(features)))
    return features, data


def svg_start(width, height):
    return ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (width, height, width, height),
            '<rect width="100%" height="100%" fill="#fff"/>',
            '<style>text{font-family:Arial,sans-serif;fill:#273449}.title{font-size:22px;font-weight:bold}.label{font-size:13px}.small{font-size:11px}</style>']


def esc(value):
    return html.escape(str(value), quote=True)


def write_svg(name, parts):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts + ['</svg>']))


def heatmap(cuisines, sim):
    cell, left, top = 72, 148, 105
    w, h = left + cell * len(cuisines) + 30, top + cell * len(cuisines) + 65
    p = svg_start(w, h)
    p.append('<text x="%d" y="36" class="title">Cuisine similarity (Cosine)</text>' % left)
    p.append('<text x="%d" y="62" class="small">Ingredient and cooking-method profiles; diagonal = self-similarity</text>' % left)
    for j, c in enumerate(cuisines):
        x = left + j * cell + cell / 2
        p.append('<text x="%d" y="%d" text-anchor="middle" class="label">%s</text>' % (x, top - 14, esc(c)))
        y = top + j * cell + cell / 2 + 5
        p.append('<text x="%d" y="%d" text-anchor="end" class="label">%s</text>' % (left - 10, y, esc(c)))
    for i, a in enumerate(cuisines):
        for j, b in enumerate(cuisines):
            value = max(0, min(1, sim[a][b]))
            red = int(255 - value * 75); green = int(245 - value * 180); blue = int(225 - value * 175)
            x, y = left + j * cell, top + i * cell
            color = '#%02x%02x%02x' % (red, green, blue)
            p.append('<rect x="%d" y="%d" width="%d" height="%d" fill="%s" stroke="white" stroke-width="2"/>' % (x, y, cell, cell, color))
            p.append('<text x="%d" y="%d" text-anchor="middle" class="label">%.2f</text>' % (x + cell / 2, y + cell / 2 + 5, value))
    write_svg('cuisine_similarity_heatmap.svg', p)


def network(cuisines, sim):
    # Keep each cuisine's two strongest links, then take the undirected union.
    links = set()
    for a in cuisines:
        ranked = sorted([b for b in cuisines if b != a], key=lambda b: sim[a][b], reverse=True)[:2]
        for b in ranked:
            links.add(tuple(sorted((a, b))))
    cx, cy, radius = 410, 330, 235
    pos = {}
    for i, c in enumerate(cuisines):
        angle = -math.pi / 2 + 2 * math.pi * i / len(cuisines)
        pos[c] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    p = svg_start(820, 700)
    p.append('<text x="40" y="40" class="title">Cuisine relationship network</text>')
    p.append('<text x="40" y="66" class="small">Undirected top-2 neighbor union per cuisine; edge labels are observed Cosine scores</text>')
    for a, b in sorted(links):
        x1, y1 = pos[a]; x2, y2 = pos[b]; v = sim[a][b]
        width = 1.3 + 5 * max(0, (v - 0.6) / 0.4)
        p.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#718096" stroke-opacity=".55" stroke-width="%.1f"/>' % (x1, y1, x2, y2, width))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        p.append('<rect x="%.1f" y="%.1f" width="43" height="20" rx="5" fill="white" opacity=".9"/>' % (mx - 21, my - 14))
        p.append('<text x="%.1f" y="%.1f" text-anchor="middle" class="small">%.3f</text>' % (mx, my, v))
    for c in cuisines:
        x, y = pos[c]
        p.append('<circle cx="%.1f" cy="%.1f" r="43" fill="#f97316" stroke="#9a3412" stroke-width="2"/>' % (x, y))
        p.append('<text x="%.1f" y="%.1f" text-anchor="middle" fill="white" style="fill:white;font-size:13px;font-weight:bold">%s</text>' % (x, y + 5, esc(c)))
    write_svg('cuisine_relationship_network.svg', p)
    return [{'source': a, 'target': b, 'cosine': sim[a][b]} for a, b in sorted(links)]


def radar(cuisines, feature_data, features):
    # Select the five profile dimensions with the greatest observed between-cuisine variance.
    variance = []
    for feature in features:
        values = [feature_data[c][feature] for c in cuisines]
        variance.append((statistics.pvariance(values), feature))
    axes = [x[1] for x in sorted(variance, reverse=True)[:5]]
    width, height, cx, cy, radius = 900, 720, 450, 390, 245
    p = svg_start(width, height)
    p.append('<text x="45" y="40" class="title">Cuisine profiles across distinctive features</text>')
    p.append('<text x="45" y="66" class="small">Five features with the greatest variance across cuisines; values are recipe prevalence (0–1)</text>')
    n = len(axes)
    for level in (0.25, 0.5, 0.75, 1.0):
        pts = []
        for i in range(n):
            angle = -math.pi / 2 + 2 * math.pi * i / n
            pts.append('%.1f,%.1f' % (cx + radius * level * math.cos(angle), cy + radius * level * math.sin(angle)))
        p.append('<polygon points="%s" fill="none" stroke="#cbd5e0" stroke-width="1"/>' % ' '.join(pts))
        p.append('<text x="%.1f" y="%.1f" class="small">%.2f</text>' % (cx + 4, cy - radius * level + 13, level))
    for i, feature in enumerate(axes):
        angle = -math.pi / 2 + 2 * math.pi * i / n
        x, y = cx + radius * math.cos(angle), cy + radius * math.sin(angle)
        lx, ly = cx + (radius + 38) * math.cos(angle), cy + (radius + 38) * math.sin(angle)
        p.append('<line x1="%d" y1="%d" x2="%.1f" y2="%.1f" stroke="#a0aec0"/>' % (cx, cy, x, y))
        p.append('<text x="%.1f" y="%.1f" text-anchor="middle" class="label">%s</text>' % (lx, ly, esc(feature)))
    colors = ['#e76f51', '#2a9d8f', '#457b9d', '#8e44ad', '#e9c46a', '#d1495b', '#577590']
    for ci, cuisine in enumerate(cuisines):
        pts = []
        for i, feature in enumerate(axes):
            angle = -math.pi / 2 + 2 * math.pi * i / n
            value = feature_data[cuisine][feature]
            pts.append('%.1f,%.1f' % (cx + radius * value * math.cos(angle), cy + radius * value * math.sin(angle)))
        p.append('<polygon points="%s" fill="%s" fill-opacity=".08" stroke="%s" stroke-width="2"/>' % (' '.join(pts), colors[ci], colors[ci]))
    for i, cuisine in enumerate(cuisines):
        x = 80 + (i % 4) * 190; y = 680 + (i // 4) * 20
        p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="4"/><text x="%d" y="%d" class="small">%s</text>' % (x, y, x + 22, y, colors[i], x + 28, y + 4, esc(cuisine)))
    write_svg('cuisine_profile_radar.svg', p)
    return axes


def main():
    for path in (COSINE_PATH, ING_PATH, METHOD_PATH):
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise IOError('Required existing result is missing or empty: ' + path)
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    cuisines, sim = read_matrix(COSINE_PATH)
    ing_features, ingredients = read_profile(ING_PATH)
    method_features, methods = read_profile(METHOD_PATH)
    if set(cuisines) != set(ingredients) or set(cuisines) != set(methods):
        raise ValueError('Cuisine labels differ between similarity and profile tables')
    features = ing_features + ['method: ' + x for x in method_features]
    profile = dict((c, dict(ingredients[c], **dict(('method: ' + k, v) for k, v in methods[c].items()))) for c in cuisines)
    heatmap(cuisines, sim)
    edges = network(cuisines, sim)
    radar_axes = radar(cuisines, profile, features)
    pairs = sorted([(sim[a][b], a, b) for i, a in enumerate(cuisines) for b in cuisines[i + 1:]], reverse=True)
    top, bottom = pairs[0], pairs[-1]
    payload = {
        'source': {'similarity': 'results/tables/similarity_matrix_cosine.csv', 'ingredient_profile': 'results/tables/cuisine_ingredient_profile.csv', 'method_profile': 'results/tables/cuisine_method_profile.csv'},
        'metric': 'cosine similarity', 'cuisines': cuisines,
        'similarity_matrix': [[sim[a][b] for b in cuisines] for a in cuisines],
        'network': {'selection': 'union of each cuisine’s two highest-scoring neighbors', 'edges': edges},
        'radar': {'selection': 'five profile features with highest population variance across cuisines', 'axes': radar_axes, 'series': [{'name': c, 'values': [profile[c][f] for f in radar_axes]} for c in cuisines]},
        'insights': {'highest_similarity_pair': {'cuisines': [top[1], top[2]], 'cosine': top[0]}, 'lowest_similarity_pair': {'cuisines': [bottom[1], bottom[2]], 'cosine': bottom[0]}, 'mean_off_diagonal_cosine': sum(x[0] for x in pairs) / len(pairs), 'pair_count': len(pairs)}
    }
    with open(os.path.join(OUT, 'visualization_data.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, 'insights.md'), 'w', encoding='utf-8') as f:
        f.write('# Mutfak benzerliği: görselleştirme ve analiz\n\n')
        f.write('## Veri ve yöntem\n\nYedi mutfağın malzeme ve pişirme yöntemi kullanım oranlarından önceden hesaplanmış Cosine matrisi kullanıldı. Matristeki 21 benzersiz mutfak çifti analiz edildi. Yeni benzerlik skoru üretilmedi. Ağ grafiğinde, her mutfağın en yüksek iki Cosine komşusunun yönsüz birleşimi gösterilir. Radar grafiği, profiller arasında varyansı en yüksek beş mevcut özelliği karşılaştırır.\n\n')
        f.write('## Bulgular\n\n')
        f.write('- En yüksek Cosine benzerliği **%s–%s: %.3f**; en düşük benzerlik **%s–%s: %.3f**.\n' % (top[1], top[2], top[0], bottom[1], bottom[2], bottom[0]))
        f.write('- 21 çiftin ortalama Cosine benzerliği **%.3f**. Cosine, profillerin kullanım oranlarının birlikte değişimine duyarlıdır; kültürel yakınlığın doğrudan kanıtı olarak yorumlanmamalıdır.\n' % payload['insights']['mean_off_diagonal_cosine'])
        f.write('- Hiyerarşik birleştirme tablosunda ilk birleşen British–German çifti (0.923), ardından Irish bu kümeye eklenir (0.906). Italian–Spanish de erken birleşir (0.871); Greek bu ikiliye katılır (0.860). Bu yapı, benzerlik matrisiyle tutarlıdır.\n')
        f.write('- Son hiyerarşik birleşmede French–Irish–British–German grubu ile Greek–Italian–Spanish grubu 0.758 benzerlikte birleşir. Bu, profillerde kuzey/batı ve güney Avrupa yönlü bir ayrım işaretidir; yalnızca yedi mutfak ve mevcut tarif örneklemi için betimleyici sonuçtur.\n')
        f.write('- Önceki değerlendirme tablosunda Jaccard ile Cosine çift sıralaması Spearman ρ=0.726; seed 1 ve seed 7 Cosine sıralama kararlılığı sırasıyla 0.969 ve 0.913 olarak raporlanmıştır. Bu değerler mevcut proje sonuçlarından aktarılmıştır.\n')
        f.write('- Profil tablosundaki kullanım oranları tarif örneklemine aittir; örnekleme, etiketleme ve temsil kapsamı sınırları nedeniyle tüm ulusal mutfaklara genellenmemelidir.\n\n')
        f.write('## Arayüz dosyaları\n\n`visualization_data.json` matris, ağ kenarları, radar serileri ve özet metrikleri sağlar. Üç SVG grafik doğrudan web arayüzüne gömülebilir.\n')
    print('Generated: results/visualization/cuisine_similarity_heatmap.svg')
    print('Generated: results/visualization/cuisine_relationship_network.svg')
    print('Generated: results/visualization/cuisine_profile_radar.svg')
    print('Generated: results/visualization/visualization_data.json, insights.md')
    print('Top pair: %s - %s (%.3f); lowest: %s - %s (%.3f)' % (top[1], top[2], top[0], bottom[1], bottom[2], bottom[0]))


if __name__ == '__main__':
    main()
