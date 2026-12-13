# Mutfak benzerliği: görselleştirme ve analiz

## Veri ve yöntem

Yedi mutfağın malzeme ve pişirme yöntemi kullanım oranlarından önceden hesaplanmış Cosine matrisi kullanıldı. Matristeki 21 benzersiz mutfak çifti analiz edildi. Yeni benzerlik skoru üretilmedi. Ağ grafiğinde, her mutfağın en yüksek iki Cosine komşusunun yönsüz birleşimi gösterilir. Radar grafiği, profiller arasında varyansı en yüksek beş mevcut özelliği karşılaştırır.

## Bulgular

- En yüksek Cosine benzerliği **British–German: 0.923**; en düşük benzerlik **British–Spanish: 0.636**.
- 21 çiftin ortalama Cosine benzerliği **0.813**. Cosine, profillerin kullanım oranlarının birlikte değişimine duyarlıdır; kültürel yakınlığın doğrudan kanıtı olarak yorumlanmamalıdır.
- Hiyerarşik birleştirme tablosunda ilk birleşen British–German çifti (0.923), ardından Irish bu kümeye eklenir (0.906). Italian–Spanish de erken birleşir (0.871); Greek bu ikiliye katılır (0.860). Bu yapı, benzerlik matrisiyle tutarlıdır.
- Son hiyerarşik birleşmede French–Irish–British–German grubu ile Greek–Italian–Spanish grubu 0.758 benzerlikte birleşir. Bu, profillerde kuzey/batı ve güney Avrupa yönlü bir ayrım işaretidir; yalnızca yedi mutfak ve mevcut tarif örneklemi için betimleyici sonuçtur.
- Önceki değerlendirme tablosunda Jaccard ile Cosine çift sıralaması Spearman ρ=0.726; seed 1 ve seed 7 Cosine sıralama kararlılığı sırasıyla 0.969 ve 0.913 olarak raporlanmıştır. Bu değerler mevcut proje sonuçlarından aktarılmıştır.
- Profil tablosundaki kullanım oranları tarif örneklemine aittir; örnekleme, etiketleme ve temsil kapsamı sınırları nedeniyle tüm ulusal mutfaklara genellenmemelidir.

## Arayüz dosyaları

`visualization_data.json` matris, ağ kenarları, radar serileri ve özet metrikleri sağlar. Üç SVG grafik doğrudan web arayüzüne gömülebilir.
