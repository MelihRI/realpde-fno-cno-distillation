# Simülasyondan Gerçeğe: NeurIPS 2026 RealPDE Yarışmasında Sekiz Hafta

*Türbülanslı bir akışı 20 kare ileriye tahmin etmek, metriği okumayı öğrenmek ve kendi kurduğumuz tuzaklar üzerine bir çalışma notu*

*Melih Yeşilyurt · Eylül 2026*

Gemi inşaatı mühendisiyim. 29 Temmuz – 27 Eylül 2026 arasında NeurIPS 2026 RealPDE yarışmasının birinci parkuruna ("Simulation-to-Real Transfer Learning") tek başıma katıldım. Elimde bir dizüstü GPU (RTX 4060, 8 GB) vardı; son haftalarda kısa süreler için RunPod'dan saatlik bir RTX 4090 kiraladım. Kodlamada, deneyleri yürütmede ve analizlerde iki yapay zekâ ajanıyla çalıştım: 30 Temmuz – 16 Eylül arasında OpenAI'nin Codex'i, 19 Eylül'den itibaren Anthropic'in Claude Code'u. Yazıda "biz" dediğimde, o dönemde kullandığım ajanla kendimi kastediyorum.

Geri çıkarılan final formülü (bölüm 2), post-processing zinciri (bölüm 4), paketleme denetimleri ve iç içe çapraz doğrulama düzeni (bölüm 5) Codex döneminden. Metriğin ayrıştırılması (bölüm 2) ve bölüm 6–12'deki çalışmalar Claude Code döneminden. Bölüm 5'teki son blok ailesinin eğitimlerini Codex yürüttü, Claude Code tamamladı; spektral kazanç ailesi Claude Code dönemine ait. Veto kapısını Codex belirsizlik aralıkları için kurmuştu; onu nokta tahminine genişletip kusurlu hale getiren adım Claude Code'undu.

Bu bir başarı hikâyesi değil, bir çalışma notu. Son resmi skorumuz 79.41 oldu ve ilk 10'a giremedik. Ama yol boyunca ölçtüğümüz şeylerin çoğu, bu tür bir yarışmaya giren herkesin işine yarayabilir: metrik aslında neyi ödüllendiriyor, yerel doğrulama gizli test setini ne kadar tahmin ediyor, hangi "iyileştirme" gerçekten iyileştirme.

## Kısaca

- **Son resmi skor: 79.41.** Yeni test setindeki ilk skorumuz 78.87'ydi. Toplam kazancın yarısından fazlası son dört günde geldi. 85 hedefiyle başladık; bu hedefin tahmin hatalarını üçte iki oranında azaltmayı gerektirdiğini sonradan ölçtük.
- **En pahalı hata, eğitim hedefinin yarışmanın metriği olmamasıydı.** Normalize uzayda MSE, gradyanın %80'ini skorlanan hatanın yalnızca %10'unu taşıyan kanala harcıyordu. Hedefi metriğe hizalamak Rel-L2 kazancını 50 kat artırdı.
- **Time skoru modelden değil, çıktının taşınmasından geliyordu.** Organizatörlerin SSS sayfası ölçülen sürenin döndürülen dizilerin taşınmasını da içerdiğini söylüyordu. Çıktıları hesaplanan değerleri değiştirmeden float16 döndürmek Time'ı +0.64 artırdı.
- **Eski ölçümleri yeni bir gözle okumak SPS kazandırdı.** "Kapandı" dediğimiz aralık genişliği eksenini, gizli setin daha büyük hatalarını modelleyerek yeniden ayarladık: SPS +0.27.
- **Tek başına kötü bir model, farklı hatalar yaptığı için değerliydi.** Organizatörlerin CNO modeli FNO'dan %13 kötü, ama ikisinin karışımı hatayı %2.4 düşürüyor. CNO'yu FNO'nun hatalarını düzeltecek şekilde eğitince bu oran %5'in üstüne çıktı. Karışımı tek bir FNO'ya damıtmak gizli sette **+0.164** getirdi; tek adımda aldığımız en büyük kazanç.
- **Kendi kurduğumuz bir doğrulama kapısı yapısal olarak kusurluydu.** Verisi simülasyon ölçeğindeydi ve gerçek verinin 7 ila 18 standart sapma dışında kalıyordu.
- **Yerel doğrulama TKE için neredeyse hiç işe yaramadı.** Yerelde +0.72 görünen bir TKE kazancı gizli sette +0.005 çıktı.

## 1. Görev

NACA 4418 kanat profili etrafındaki akış. Gerçek veri, PIV (parçacık görüntülemeli hız ölçümü) ile ölçülmüş hız alanlarından oluşuyor; yanında aynı koşulların CFD simülasyonları da veriliyor. Model 20 kare görüyor ve sonraki 20 kareyi tahmin ediyor: 32×64'lük bir ızgarada u, v ve p kanalları. Gerçek veride basınç ölçülmediği için p her zaman sıfır.

- **Koşullar:** hücum açısı 0°, 5°, 10°, 15° ve 20°; Reynolds sayısı 2,968 ile 27,975 arası. Gizli test setinde 210 örnek var.
- **Veri:** 81 gerçek yörünge (82 dosyadan biri, organizatörlerin duyurduğu gibi, başka bir dosyanın kopyası) ve her biri 1,000 kare olan 100 simülasyon yörüngesi.
- **Kısıtlar:** `pytorch 2.2.2` Docker imajı, yalnızca torch ve numpy (scipy yok, einops yok), açılmış hali en fazla 256 MB olan bir paket, toplam 300 saniye, günde bir gönderi.
- **Başlangıç kiti:** organizatörlerin önceden eğittiği FNO, CNO ve Transolver modelleri. Her birinin yalnız simülasyonla ve simülasyon + gerçek veriyle eğitilmiş iki sürümü var.

## 2. Puanlama: metriği okumak

Beş alt skor var:

| alt skor | ölçtüğü | puana dönüşüm |
|---|---|---|
| Rel-L2 | tüm alanın göreli L2 hatası | 100 / (1 + 0.5 · hata) |
| TKE | türbülans kinetik enerjisi haritasının hatası | aynı |
| MVPE | 36 sonda noktasında zaman ortalamalı hız hatası | aynı |
| Time | örnek başına çıkarım süresi | 100 / (1 + √(t / 0.729)) |
| SPS | belirsizlik aralıklarının kalitesi | kapsama ve genişliğe göre |

**Final skorun formülü yayımlanmıyor.** Halka açık 20 leaderboard satırından geri çıkardık. Formül ağırlıklı bir kuvvet ortalaması:

```
final = ( 0.5·Rel^p + 0.1·TKE^p + 0.1·MVPE^p + 0.1·Time^p + 0.2·SPS^p )^(1/p),   p = 0.6854
```

Organizatörler bunu doğrulamadı. Ama sonradan aldığımız bütün resmi sonuçları altı ondalık basamağa kadar doğru tahmin etti.

**SPS'in içinde doğruluk gizli.** Skorlayıcıyı cebirsel olarak açınca SPS yaklaşık olarak iki çarpana ayrılıyor:

```
SPS ≈ 100 · A · verimlilik
A   = 0.5·(1 − d′) + 0.3·(1 − t′) + 0.2·(1 − m′),    x′ = x / (0.5 + x)
```

Burada d, t ve m sırasıyla Rel-L2, TKE ve MVPE hataları. A yalnızca tahmin hatasına bağlı ve SPS için **aşılamaz bir tavan**. v18 gönderimizde A = 68.6'ydı, SPS ise 36.2 (verimlilik 0.53). Aralık politikası ne kadar iyi olursa olsun, SPS bu tavanı geçemez.

Verimliliği artırmanın bir yolu var mı diye bir "kâhin" deneyi yaptık: her hücreye, gerçek hatayı bilen ve tam o genişlikte bir aralık koyduk. Verimlilik 0.84'e çıkıyor, ama bu avantajın tamamı tek tek hücre ölçeğinde yaşıyor. Kâhini 4×4'lük bloklar üzerinde ortaladığınızda verimlilik 0.63'e iniyor, yani bizim gönderdiğimiz politikanın (0.65) altına. Öğrenilebilir her belirsizlik modeli pürüzsüz bir alan üretir, dolayısıyla bizim basit politikamızı geçemez. **SPS'teki açık, aralık şeklinin değil, doğruluğun açığı.**

**Her alt skorun gerçek değeri, görünen ağırlığından farklı.** Rel-L2 hem finale doğrudan hem de A üzerinden SPS'e etki ettiği için, bir alt skora +1 puan eklemenin finale etkisi şöyle (v18 civarında):

| alt skor | doğrudan | SPS üzerinden | toplam |
|---|---|---|---|
| Rel-L2 | +0.473 | +0.196 | **+0.669** |
| MVPE | +0.095 | +0.076 | +0.171 |
| TKE | +0.101 | +0.058 | +0.159 |

Bir puanlık Rel-L2 artışı, bir puanlık TKE artışının 4.2 katı değerinde. Bunu yarışmanın son haftasında hesapladık ve tablo acı bir gerçeği gösterdi: o güne kadar kurduğumuz her yöntem ailesi, en az değerli eksen olan TKE'yi iyileştiriyordu.

## 3. Başlangıç noktası ve model seçimi

Organizatörlerin, simülasyonda ön-eğitilip gerçek veride ince ayarlanmış FNO'su (Fourier Neural Operator) 50.4 milyon parametreli. Spektral çekirdekler kompleks sayı olduğu için bu, 100.7 milyon reel sayı ve fp16'da 201.4 MB demek. 256 MB'lık paket sınırı, mimarinin en fazla 1.27 kat büyümesine izin veriyor. "Daha büyük model" seçeneği baştan kapalıydı.

Kitteki üç modeli aynı doğrulama havuzunda (198 pencere, post-processing yok, dizüstü GPU'da) karşılaştırdık:

| model | Rel-L2 hatası | örnek başına süre |
|---|---|---|
| **FNO** | **0.0774** | **0.015 s** |
| CNO | 0.0841 | 0.071 s |
| Transolver | 0.1272 | 0.129 s |

FNO hem en doğru hem de 5 ila 9 kat daha hızlı model. Temmuz'da eşit ağırlıklı bir metrikle denediğimiz FNO + CNO karışımlarında optimizasyon ikinci modele sıfır ağırlık vermişti; bu sonuç son hafta tersine döndü (bölüm 10). Yalnız simülasyonla eğitilmiş checkpoint'ten başlayıp tüm veriyle yeniden eğitmeyi de denedik; sonuç, organizatörlerin simülasyon + gerçek modelinin belirgin şekilde altında kaldı. Organizatörlerin FNO'su başlangıç noktamız oldu ve öyle kaldı.

## 4. Birinci dönem: post-processing zinciri

İlk haftalarda, modelin çıktısını girdi karelerinden gelen bilgiyle düzelten bir zincir kurduk. Her halka çapraz doğrulamayla seçildi ve hepsi GPU'da tek geçişte çalışıyor:

1. **Genlik düzeltmesi.** Model dalgalanmaları sönümlüyor. Zaman ortalaması son girdi karesine göre kanal başına küçük bir katsayıyla düzeltiliyor, dalgalanmalar büyütülüyor (u ×1.11, v ×1.056).
2. **Kanal hizalama.** u kanalı zaman ekseninde bir kare kaydırılıyor. Başlangıçta iki kareydi; neden değiştiğini aşağıda anlatıyorum.
3. **Sonda düzeltmesi.** MVPE'nin ölçüldüğü 36 noktada, 8 zamansal özniteliğe dayanan bir ridge regresyonu.
4. **Girdi enerjisi interpolasyonu.** Akış yönündeki her x konumu için ayrı bir karışım katsayısı (toplam 64 parametre).
5. **Durgun hücre çapası.** Neredeyse hareketsiz hücreler son ölçülen değere sabitleniyor.
6. **Belirsizlik aralıkları.** Yarı genişlik = taban + eğim · |son girdi − tahmin| + eğim · zamansal std. Eğitim dağılımının %90'lık dilimiyle üstten sınırlanıyor ve merkezi son girdiye doğru kaydırılıyor.

Modelin kendisinde yalnızca son iki katmanı (8,707 parametre) eğittik. Gövdeyi ve BatchNorm'u dondurduk, çünkü batch boyutu 1'deyken BatchNorm istatistiklerinin daha ilk adımda kaydığını gördük. Eğitilen başlığı, orijinal başlıktan ona uzanan yönde 2.8 kat ileriye ekstrapole ettik.

İlk resmi skorumuz 82.60'tı. Ancak 5 Ağustos'ta organizatörler, girdi ve hedef pencerelerinin örtüşmesini kaldırmak için test setini yeniden kurdu ve eski skorlar geçersiz oldu. Zincirin olgun hali (v17) yeni sette 78.87 aldı.

Pahalı bir pratik ders: iki gönderimiz sıfır puan aldı, çünkü modelin import ettiği `rpde_baselines/` klasörü zip'in kökünde yoktu. O günden sonra her paket, gönderilmeden önce açılıp kök düzeni, CRC, hash ve boş bir ortamda soğuk başlatma testinden geçirildi.

## 5. İkinci dönem: disiplin ve kendi kurduğumuz tuzak

Ağustos ortasından itibaren her yöntem ailesi aynı süreçten geçti. Önce, sonuçlar görülmeden bir protokol donduruldu. Ardından iç içe çapraz doğrulama geldi: 5 Reynolds ve 5 hücum açısı dış katı, her birinde 4 iç kat ve 3 tohum, yani aile başına 150 eğitim. Sonra 242 pencerelik bir havuzda mevcut gönderiyle karşılaştırma ve en sonda bir "veto" kapısı.

Üç aile bu süreçten geçti:

| aile | eğitilen kısım | dış katlarda ortalama kazanç | sonuç |
|---|---|---|---|
| başlık çorbası (3 tohum) | 8,707 parametre | +0.017 | v18 olarak gönderildi: 78.91 |
| son FNO bloğu | son blok | +0.028 | karşılaştırmayı geçti, vetoda kaldı |
| spektral kazanç adaptörü | 8 tensör | +0.153 | karşılaştırmayı geçti, vetoda kaldı |

Veto kapısı, gerçek veride karşılığı olmayan 18 simülasyon koşulundan alınmış 216 pencere üzerinde çalışıyordu. Fikir makuldü: model görmediği koşullarda bozuluyor mu? Ama verinin istatistiklerine ancak iki aday kapıda kaldıktan sonra baktık:

| veri | ortalama \|u\| | normalize z ortalaması (u) |
|---|---|---|
| skorlanan türden gerçek veri (242 pencere) | 0.155 | 0.00 |
| veto verisi (216 pencere) | 0.877 | **+7.25** |

Veto verisi simülasyon genliğindeydi. Dağılımın tamamı 7 standart sapma kaymıştı; 99. yüzdelik +12.3'te, en uç değer +18.1'deydi. Yani kapı, modeli girdi aralığının çok dışında, yarışmanın hiç skorlamadığı bir veride yargılıyordu.

Bunun ne anlama geldiğini en açık, bir sonraki bölümdeki gecikme değişikliği gösterdi. Kanal gecikmesi, tahmine kaç tane ölçülmüş girdi karesinin kopyalanacağını belirliyor. Gerçek veride modele daha çok güvenmek kazandırıyor. Modelin çalışamadığı veride ise daha çok kopyalamak kazanıyor. Kapı "modele ne kadar güveniyorsun?" sorusunu modelin çalışamadığı bir veride soruyordu. Bu yüzden **modele daha çok güvenen her iyileştirmeyi cezalandırmaya yapısal olarak mahkûmdu.** Sonunda vetoyu, eğitimden tamamen çıkarılmış üç Reynolds grubundan oluşan, gerçek veriye dayalı bir kapıyla değiştirdik.

Yeni kapıyı kurarken aynı hatayı iki kez daha yaptık ve ikisini de ancak referansı önce ölçünce yakaladık:

- "Hiçbir piksel 4 standart sapmayı aşmasın" eşiği, skorlanan havuzun kendisini reddederdi. Gerçek PIV verisinde tekil pikseller 12 standart sapmaya kadar çıkabiliyor.
- "Dalgalanma enerjisi oranı en az 0.92 olsun" eşiği, başlangıç modelinin kendisini reddederdi (0.75). 0.92, post-processing'den geçmiş alanın ölçümüydü; aynı adı taşıyan ama farklı bir büyüklük.

Buradan çıkan kural: **mutlak eşik koyma.** Her eşiği önceden ölçülmüş bir referansa göre ifade et ve o referansı aynı tabloya yaz.

## 6. Gizli sete sorulan sorular: kapandığını sandığımız eksenler

**Aralık genişliği.** v18'in bütün aralıklarını tek bir k sabitiyle çarpan iki "sonda" gönderisi yaptık. Nokta tahmini bit düzeyinde aynı kaldığı için yalnızca SPS değişebiliyordu:

| k | SPS | final |
|---|---|---|
| 0.7 | 33.19 | 78.136 |
| **1.0 (v18)** | **36.23** | **78.911** |
| 1.4 | 35.84 | 78.842 |

Eğri asimetrik: kapsamı kaybetmek pahalı, genişlik cezası ise yumuşak. Aynı ayar için yerel SPS tahminimiz 49.2'ydi, gizli sette 36.2 çıktı; aralıkları yerel SPS'e bakarak ayarlamak mümkün değildi. O gün bu ekseni kapattık. Aynı üç ölçümü beş gün sonra başka bir gözle okuyunca ekseni yeniden açtık (bölüm 9).

**Süre.** Post-processing, çalışma süresinin %25'ini tutuyordu. NumPy'deki bu kuyruğu GPU'ya taşıdık. İzole ölçümde 2.37 kat hızlıydı; gerçek akışa entegre edilince 1.275 kat **yavaş** çıktı. Bu ekseni de kapattık. Asıl sebebi, Time'ın neyi ölçtüğünü bilmememizdi (bölüm 9).

**Post-processing'i doğru ağırlıklarla yeniden kontrol etmek.** Zincirin parametreleri Temmuz'da eşit ağırlıklı bir metrikle seçilmişti. Leaderboard ağırlıklarıyla yeniden taradığımızda beş parametreden dördü zaten iç optimumdaydı. Yanlış olan tek parametre kesikli olanıydı: u kanalının gecikmesi. Sürekli parametreler düz ve birbirine bağlı yüzeylerde, yanlış ağırlıkla seçilseler bile optimuma yakın düşüyor. Bir tamsayının böyle bir tamponu yok; ağırlıklar değişince hangi tamsayının kazandığı da değişebiliyor. Gecikmeyi 2'den 1'e indirmek dört ayrı doğrulama havuzunun hepsinde kazandırdı. Bu değişikliği taşıyan v21 gizli sette **79.003** aldı (+0.092); Rel-L2 +0.156 arttı.

## 7. Asıl bulgu: model hiç düzgün eğitilmemişti

Son haftaya girerken kendimize basit bir soru sorduk: modeli neden hiç ciddi bir fine-tune'a sokmadık? Kayıtlara baktığımızda cevap açıktı, çünkü sokmamıştık.

- Projenin tamamında **bütün parametreleri eğitmeye harcanan süre 22.3 dakikaydı**. 8,707 parametrelik başlığa ise 19.5 saat harcanmıştı.
- Gerekçe 8 GB'lık dizüstü GPU'ydu. Oysa tam fine-tune 2.07 GB kullanıyordu ve kayıtlarda tek bir bellek taşması yoktu.
- Asıl sorun loss fonksiyonundaydı. Eğitim normalize edilmiş uzayda MSE ile yapılıyordu. Normalizasyonda std_u = 0.0968 ve std_v = 0.0160 olduğu için, v'deki bir hata aynı fiziksel büyüklükteki bir u hatasından **36.8 kat** ağır sayılıyordu.

Kalibrasyon havuzunda ölçtük:

| | u | v |
|---|---|---|
| Rel-L2 paydasındaki enerji payı | %99.3 | %0.7 |
| skorlanan hatadaki pay | %90.3 | %9.7 |
| **normalize MSE'nin gradyan payı** | **%20.2** | **%79.8** |

Gradyanın beşte dördü, skorlanan hatanın onda birini taşıyan kanala gidiyordu. Üstelik checkpoint'ler, leaderboard Rel-L2'ye 5/7 ağırlık verirken, eşit ağırlıklı bir ortalamayla seçiliyordu.

Düzeltme, loss'u skorlayıcının kendisi yapmaktı: normalizasyonu geri alıp fiziksel birimlerde, skorlayıcıyla 10⁻¹⁵ hassasiyetinde aynı sonucu veren bir göreli L2.

```python
# Eski: normalize uzayda MSE. v hatası u hatasından 36.8 kat ağır.
loss = ((pred_norm - target_norm) ** 2).mean()

# Yeni: fiziksel uzayda (normalizasyon geri alınmış) göreli L2, skorlayıcıyla aynı tanım
p = pred[..., :2].flatten(start_dim=1)           # u, v
t = target[..., :2].flatten(start_dim=1)
num = torch.sqrt(((p - t) ** 2).sum(dim=1) + 1e-12)
den = torch.sqrt((t ** 2).sum(dim=1) + 1e-12).clamp_min(1e-8)
loss = (num / den).mean()                         # örnek başına oranların ortalaması
```

Bir tuzak da vardı. L2 hatasını en aza indiren tahmin koşullu ortalamadır, yani saf bir Rel-L2 loss'u dalgalanmaları söndürerek hatayı düşürebilir. Tahminin dalgalanmalarını bir g katsayısıyla ölçeklediğimizde Rel-L2 g ≈ 0.70'te minimuma iniyor, leaderboard puanı ise g = 1.00'de maksimumda. Bu yüzden eğitime, dalgalanma enerjisi oranı başlangıçtaki değerin %95'inin altına düşen checkpoint'leri reddeden bir koruma ekledik.

## 8. Kiralık GPU ile tam fine-tune

**Veri.** Tam fine-tune, eski eğitim indeksindeki bir sızıntıyı ortaya çıkardı: 2,135 pencerenin 642'si kalibrasyon pencereleriyle çakışıyordu. Yalnızca son blok eğitilirken bu zararsızdı; tüm model eğitilirken değil. Veriyi, aralarında 10 karelik koruma boşluğu bulunan beş ayrık havuza böldük:

| havuz | pencere | rolü |
|---|---|---|
| DENSE | 14,400 | eğitim; her başlangıç karesi kullanıldı (eskisinin 6.7 katı) |
| DIAG | 198 | model seçimi |
| GROUP-GATE | 154 | Re 6300, 13950 ve 25425 eğitimden tamamen çıkarıldı; genelleme kapısı |
| CAL-243 | 243 | post-processing'in yeniden kalibrasyonu |
| EVAL-242 | 242 | aday başına yalnızca bir kez kullanılan son doğrulama |

**Eğitici.** AdamW (β = 0.9 / 0.95); ağırlıkları sıfıra değil önceden eğitilmiş değerlerine doğru çeken L2-SP regularizasyonu; warmup ve ardından cosine öğrenme oranı; ağırlıkların üstel hareketli ortalaması (EMA, 0.999); dondurulmuş BatchNorm; leaderboard ağırlıklarıyla checkpoint seçimi.

**Donanım.** RunPod'da saati 0.75 dolar olan bir RTX 4090. Pencere başına 12.5 ms ile dizüstü RTX 4060'tan 6.8 kat hızlı. İlk faz yaklaşık bir GPU-saati sürdü.

**Faz A: nedensellik.** Üç çapraz doğrulama katı, hücre başına 32,000 pencere:

| hücre | loss | ortalama ΔRel-L2 puanı |
|---|---|---|
| A0 | eski normalize MSE | +0.0006 |
| A1 | fiziksel göreli L2 | **+0.0284** |
| A7 | A1 + 0.01 × zamansal spektrum | +0.0251 |

Metriğe hizalanmış loss **50 kat** daha etkiliydi ve her katta pozitifti. Ama önceden koyduğumuz +0.10 eşiğinin yalnızca beşte biri kadardı.

**Faz B: veri ve simülasyon.**

- Yalnızca gerçek veriyle, ama 14,400 pencereyle: ΔRel-L2 **+0.136**, yani Faz A'nın 4.8 katı. Kazanç yaklaşık 9 epoch'a denk gelen 128 bin pencerede zirve yaptı ve 400 bin pencerede +0.071'e geriledi. Daha fazla veri işe yaradı, daha uzun eğitim yaramadı.
- Simülasyon verisini 1:1 oranında karıştırmak Rel-L2 kazancını yavaşlattı ve modelin gerçek verideki dalgalanmaları daha çok söndürmesine yol açtı. Koruma eşiğinin altında kaldığı için seçilebilir tek bir checkpoint bile üretmedi. Yarışmanın adı "simülasyondan gerçeğe transfer" olsa da, zaten simülasyonla ön-eğitilmiş bir modelden başladığımız bu ayarda ek simülasyon verisi zarar verdi.
- Üç farklı tohum neredeyse aynı fonksiyona yakınsadı (+0.1364, +0.1366, +0.1364). Ağırlık ortalaması (model soup) bu yüzden kazanç getirmedi.

**WiSE-FT.** Önceden eğitilmiş ve fine-tune edilmiş ağırlıklar arasında doğrusal interpolasyon: θ(α) = (1 − α)·θ₀ + α·θ_ft (Wortsman ve ark., 2022). Her α için tüm post-processing yeniden kalibre edildi. Farklar v21'e göre, iki bağımsız havuzda (CAL-243 / DIAG):

| α | ΔRel-L2 | ΔSPS | ΔTKE |
|---|---|---|---|
| 0.50 | +0.179 / +0.179 | +0.253 / +0.220 | −0.672 / −0.822 |
| **0.75** | **+0.195 / +0.191** | **+0.273 / +0.232** | −0.733 / −0.886 |
| 1.00 (yalnız fine-tune) | +0.174 / +0.168 | +0.193 / +0.153 | −0.751 / −0.885 |
| 1.25 | +0.155 / +0.144 | +0.027 / −0.012 | −0.895 / −1.025 |

α = 0.75, önceden eğitilmiş ağırlıklara daha yakın olduğu hâlde fine-tune edilmiş uç noktadan daha fazla Rel-L2 ve SPS kazandırdı. Aynı desen, farklı bir loss ile eğitilen modellerde de tekrarlandı. Uç noktanın ötesine gitmek (α = 1.25) ise zarar verdi.

**TKE sorunu ve A7.** Rel-L2 ile eğitilen model zamansal varyansı uzayda farklı dağıtıyordu ve kalibrasyon bunu telafi edemiyordu; yerel TKE 0.7 ila 0.9 puan düşüyordu. Bir pikseldeki TKE, o pikseldeki zamansal genliklerin karelerinin toplamı. Bu yüzden piksel başına genlik spektrumunu kısıtlayan küçük bir terim (0.01 ağırlıkla) ekledik. Rel-L2 kazancının neredeyse tamamı korundu (+0.132; A1'de +0.136). Eğitim ilerledikçe ham TKE değişimi −0.35'ten +0.28'e döndü ve koruma bir kez bile devreye girmedi.

**E6.** A7 loss'uyla eğitim, WiSE-FT α = 0.75, dalgalanma ölçeğinin yeniden seçilmesi ve kalibrasyonun baştan fit edilmesi. Eğitimden tamamen çıkarılmış Reynolds gruplarında da Rel-L2 +0.142 arttı. Önceden dondurduğumuz beş son doğrulama kriterinden dördünü geçti. Beşincisinde ("hiçbir doğruluk alt skoru 0.25'ten fazla düşmesin") yerel TKE'deki −0.58'lik düşüş yüzünden kaldı. Eşiği gevşetmedik ve bu sonucu olduğu gibi kaydettik. Göndermeye ise kanıta bakarak karar verdik: yerel TKE değişimlerinin gizli sete neredeyse hiç geçmediğini biliyorduk. Sonuç: **79.113**, v21'e göre +0.110.

## 9. Son dört gün (1): Time ve SPS'i gizli sete göre ayarlamak

**Time neyi ölçüyor?** Organizatörlerin SSS sayfasını satır satır okuyana kadar bunu bilmiyorduk. Model yükleme ve bir ısınma çağrısı ölçülmüyor. Ölçülen bölge, girdinin sürecinize gönderilmesinden sonucun geri dönmesine kadar olan süre; **döndürdüğünüz dizilerin taşınması da buna dahil.** Organizatörlerin kendi ölçümü: yalnız float32 tahmin için değerlendirme sisteminin payı ~2 ms/örnek, float32 aralıklarla ~8 ms/örnek, float64'te bunun iki katı. Bizim resmi süremiz 8.58 ms/örnekti. Yani Time skorumuzun büyük kısmı modelin hesabı değil, döndürdüğümüz baytlardı.

Puanlayıcı tahmin ve aralıkları okurken zaten float32'ye çeviriyor. Bu yüzden:

- **Çıktıları float16 döndürdük.** Tahmin en yakına yuvarlandı. Alt sınırı aşağı, üst sınırı yukarı yuvarladık; hiçbir aralık hesaplanandan dar olmadı. Doğruluk değişmedi, SPS aralıklar mikroskobik genişlediği için hatta biraz arttı.
- **NumPy'nin float32→float16 dönüşümü skaler kod** olduğu için ilk denemede paket %26 yavaşladı. Dönüşümü torch'un vektörleştirilmiş çekirdeğine taşıdık. Yönlü yuvarlamayı da float16 bit düzeninde ±1 adımla yaptık; 12 milyon test değerinde `np.nextafter` ile bit bit aynı.
- **Statik çapa ve aralık hesabını GPU'ya taşıdık**, aynı işlem sırasıyla. Artık CPU'ya yalnız float16 diziler kopyalanıyor.

**Aralık genişliği, yeniden.** Bölüm 6'daki üç sonda ölçümü şunu söylüyordu: gizli sette genişletmenin bedeli (k = 1.4'te −0.40 SPS) yereldekinden (−1.3 ile −1.6) çok daha küçük. Yani gizli setin en iyi genişliği yereldekinin sağında, çünkü gizli setteki hatalar daha büyük (resmi / yerel Rel-L2 hata oranı ~1.5). Bunu basit bir modelle yakaladık: yerel artıkları bir s katsayısıyla büyütüp v18'in gizli setteki eğrisini en iyi tutturan s'yi bulduk (s ≈ 1.2). Aynı s ile bizim modelimizin en iyi genişliği k ≈ 1.15 çıktı; yerel ölçüm 1.0–1.05 diyordu.

İkisini birlikte gönderdik (E7gk). Beş alt skor ayrı raporlandığı için etkiler ayrışıyordu:

| alt skor | E6 | E7gk | fark |
|---|---|---|---|
| Rel-L2 / TKE / MVPE | 93.96 / 77.12 / 92.99 | aynı | ~0 |
| Time | 90.21 | 90.85 | **+0.64** |
| SPS | 36.65 | 36.92 | **+0.27** |
| final | 79.113 | **79.242** | **+0.130** |

SPS, genişlik modelinin tahmininin ~%80'i kadar arttı. Time beklediğimizden az arttı: süre 8.58'den 7.39 ms'ye indi, biz 3–4 ms bekliyorduk. Değerlendirme sistemi float16'yı taşımadan önce float32'ye çeviriyor olabilir; bunu ayırt edecek bir gönderi hakkımız kalmadı.

## 10. Son dört gün (2): farklı hatalar yapan bir model

**Önce hatanın anatomisi.** Modelimizin (E6) hatasının %85'i FNO'nun zaten temsil ettiği düşük frekanslarda. Hata hücum açısıyla iki katına çıkıyor (0°'de 0.05, 20°'de 0.11) ve ilk tahmin karesinde model, son kareyi kopyalamaktan bile kötü. Ama asıl şaşırtıcı sayı başkaydı: gizli setteki hata (0.1285), en zor yerel sınıftaki hatadan bile büyük.

**Farklı modellerin tahminlerini ortalamak işe yarar mı?** Ham çıktılarda ölçtük (DIAG / GROUP-GATE):

| karışım | Rel-L2 hatası (E6 modeline göre) |
|---|---|
| E6'nın FNO'su ile başka FNO varyantları | −%0.1 ile −%0.3 |
| **0.75 · FNO + 0.25 · CNO** | **−%2.4 / −%3.1** |
| + Transolver ya da yalnız simülasyonla eğitilmiş modeller | kötüleştiriyor |

Bütün FNO varyantlarımız aynı fonksiyondu. CNO ise tek başına %7–13 kötü olmasına rağmen *farklı* hatalar yapıyordu. Temmuz'daki karşılaştırma bunu göremedi, çünkü eşit ağırlıklı bir metrikle ve eski modellerle yapılmıştı.

**Ama CNO pahalı.** Örnek başına 649 GFLOP; FNO'nun 3.1 GFLOP'unun ~200 katı. Gönderide çalıştırmak Time'dan kazancın tamamını yerdi.

**Çözüm: damıtma ve boosting.**

1. **Damıtma.** FNO'yu gerçek hedefler yerine karışımın çıktılarına eğittik. Öğretmen (dondurulmuş FNO + fp16 CNO) her adımda anlık hesaplanıyor. Batch'lerin yarısında girdileri mixup ile harmanladık ve öğretmen bu sentetik girdileri de etiketledi ("function matching"). Tek model kaldığı için Time maliyeti yok.
2. **Boosting.** Organizatörlerin CNO'sunu olduğu gibi kullanmak yerine, dondurulmuş FNO'nun ortağı olarak eğittik. Loss, karışımın gerçek hedefe göre Rel-L2'siydi; yani CNO doğrudan FNO'nun hatalarını düzeltmeyi öğrendi. İki turda öğretmen karışımının hatası −%2.4'ten **−%5.35**'e indi. Seçimde kullanılmayan havuzlarda da tuttu: CAL-243'te −%5.18, GROUP-GATE'te −%5.40.
3. **Öğrenci her turda biraz daha yaklaştı:**

| tur | öğretmen | ham Rel-L2 hatası (DIAG / GATE) | E7gk'ye göre yerel final (üç havuz) |
|---|---|---|---|
| D1 | FNO + resmi CNO | −%0.84 / −%1.23 | +0.011 … +0.034 |
| D3 | + mixup | −%0.97 / −%1.38 | +0.019 … +0.045 |
| D5 | FNO + boosting'li CNO | −%1.46 / −%1.31 | +0.051 … +0.060 |
| **D6** | aynı, bir tur daha | **−%1.59 / −%1.44** | **+0.059 … +0.068** |

D6'dan sonra öğrenci doydu. Öğretmen güçlenmeye devam etse de sonraki her deneme seçim havuzunda küçük bir kazanç, eğitimde hiç görülmemiş Reynolds gruplarında ise kayıp gösterdi. Denediklerimiz:

- zorlukla ağırlıklandırılmış damıtma (öğretmenin zorlandığı pencerelere daha çok ağırlık)
- Reynolds sayısını taklit eden genlik ölçekleme ile veri artırma
- damıtmadan sonra gerçek hedeflerle kısa fine-tune
- sıfırdan tek uzun damıtma
- sıfırdan eğitilen küçük bir CNO "düzeltici" (32 GFLOP)

Öğrenci eğitim penceresinde öğretmeni iyi taklit ediyordu. Kalan açık kapasitede değil, genellemedeydi.

**Son adım: post-processing'i yeni modele göre ayarlamak.** Zincirin sabitleri eski modeller için seçilmişti. Yeni modelde ikisini değiştirmek üç havuzda da kazandırdı:
- son girdiye çekme katsayısı: u kanalında 0.036 → 0
- aralık merkezi kaydırması: u kanalında 0.475 → 0.4

İkincisini yerel ölçüme göre değil, genişliği doğru bulan gizli set hata modeline göre seçtik.

**Sonuç (E16):**

| alt skor | E7gk | E16 | fark |
|---|---|---|---|
| Rel-L2 | 93.962 | 94.093 | **+0.131** |
| TKE | 77.117 | 76.968 | −0.149 |
| MVPE | 92.989 | 93.002 | +0.013 |
| Time | 90.852 | 90.942 | +0.090 (gürültü) |
| SPS | 36.924 | 37.346 | **+0.422** |
| **final** | **79.242** | **79.406** | **+0.164** |

Yerel tahminimiz +0.08–0.09 idi; aynı Time ile gizli setteki kazanç +0.156, yani ~1.8 katı. Yorumumuz şu: bir karışımın ayırt edici bilgisi en çok zor verilerde işe yarıyor, gizli set de yerel havuzlarımızın hepsinden zor.

**Denediğimiz makaleler.** Önerilen üç makaleyi de aynı yolla sınadık: önce uygulanabilir mi, sonra ucuz bir tavan ölçümü.
- **2601.18817 (POD tabanlı indirgenmiş model):** Gerçek hedefleri makalenin kullandığı 15 POD moduna izdüşürünce kalan hata 0.094. Bu, geleceği bilen kusursuz bir katsayı tahmincisinin ulaşabileceği en iyi değer. Bizim modelin gerçek tahmin hatası ise 0.074; yöntem en iyi durumda bile modelimizi geçemiyordu.
- **2604.27158 (FNO + Lattice Boltzmann):** Çıkarımda gerçek akışın çözücüsünü gerektiriyor; bizde yok.
- **2609.22129 (Helix-FNO, ağırlıklı damıtma):** Ağırlıklı damıtmayı denedik; yukarıdaki listedeki ilk madde. Kazanç yok.

## 11. Yerel doğrulama gizli seti ne kadar tahmin ediyor?

Elimizde üç eşleştirilmiş ölçüm var. İlk ikisinde aynı 242 yerel pencerede ölçülen farkı gizli setteki gerçek farkla karşılaştırabiliyoruz:

| alt skor | v21: yerel → gizli | E6: yerel → gizli |
|---|---|---|
| Rel-L2 | +0.125 → +0.156 | +0.187 → +0.110 |
| TKE | +0.725 → **+0.005** | −0.584 → −0.118 |
| MVPE | +0.013 → −0.202 | +0.060 → +0.103 |
| SPS | +0.418 → +0.131 | +0.280 → +0.293 |
| final | +0.236 → +0.092 | +0.098 → +0.110 |

Üçüncüsü E16: üç yerel havuzda +0.08–0.09 final tahmin ettik, gizli sette aynı Time ile +0.156 geldi. TKE yerelde arttı, gizli sette düştü.

- **Gizli TKE neredeyse hiç kıpırdamadı:** v17, v18, v21, E6, E7gk ve E16'da 77.24'ten 76.97'ye. Oysa v21'e kadarki bütün yöntem aileleri yerel TKE kazancına bakılarak seçilmişti.
- **Alt skor bazındaki aktarım oranları ölçümden ölçüme iki kat oynuyor.** Tahminleri tek sayı olarak değil, aralık olarak vermek gerekiyor.
- **Süre ölçümü gürültülü.** Aynı işlem yüküne sahip gönderiler arasında time skoru 0.33 puana kadar oynadı; bu, finalde yaklaşık 0.03 demek.

## 12. 85 neden olmadı: tavan hesabı

E16'nın resmi sonucundan başlayıp üç tahmin hatasını ortak bir katsayıyla küçülttüğümüzde (süre ve aralık verimliliği sabit):

| hedef final | gereken hata azaltımı | gereken Rel-L2 hatası |
|---|---|---|
| 79.41 (E16) | — | 0.126 |
| 80 | %8 | 0.116 |
| 81 | %20 | 0.100 |
| 82 | %32 | 0.086 |
| 83 | %43 | 0.072 |
| 85 | %64 | 0.046 |

Hatasız bir tahmin bile, bu süre ve aralık verimliliğiyle 89.25 verirdi. Bütün çalışmamızın v21'den E16'ya sağladığı Rel-L2 hata azaltımı %4.2. 85 bunun ~15 katını istiyordu.

## 13. Dersler

1. **Organizatörlerin değerlendirme ve SSS sayfalarını ilk gün satır satır oku.** Time skorumuzun çoğunun çıktı taşımasından geldiğini son dört günde öğrendik; bu bilgi başından beri oradaydı.
2. **Metriği optimize etmeden önce cebirsel olarak ayrıştır.** SPS'in doğruluk tavanı ve alt skorların gerçek ağırlıkları, haftalarca yanlış eksende çalıştığımızı gösterdi.
3. **Eğitim loss'u ve checkpoint seçim ölçütü, skorlanan metrikle aynı olmalı.** Normalizasyon masum bir ön-işleme adımı gibi görünür, ama kanalların göreli ağırlığını 37 kat değiştirebilir.
4. **Kısıt varsayımlarını ölç.** "8 GB yetmez" varsayımı, modelin hiç tam eğitilmemesine yol açtı. Gerçek kullanım 2 GB'tı.
5. **Farklı hatalar yapan modelleri ara.** Tek başına en iyi model tek iyi model değildir. Tek başına %13 kötü bir CNO, FNO'yla birlikte hatayı %2.4 düşürdü; FNO'nun kendi varyantları hiçbir şey katmadı. Karışımı çalıştırmak pahalıysa damıt.
6. **Yerel ölçümü güvenilmez olan ayarları gizli setin az sayıdaki ölçümüyle kalibre et.** Üç eski sonda gönderisine oturtulmuş basit bir hata ölçeği modeli aralık genişliğini doğru yere taşıdı (+0.27 SPS); aralık merkezini seçerken de onu kullandık.
7. **Bir doğrulama kapısını dondurmadan önce verisine bak.** Mutlak eşik koyma; her eşiği ölçülmüş bir referansa göre ifade et.
8. **Yerel doğrulamaya alt skor bazında güvenme.** Aktarım oranlarını eşleştirilmiş gönderilerle ölç ve tahminleri aralık olarak ver.
9. **Ağırlıklar ya da model değişince kesikli seçimleri ve sabitleri yeniden kontrol et.** Tamsayı bir gecikme sessizce ters döndü; yeni model eski çapa ve aralık merkezi sabitlerini istemedi.
10. **WiSE-FT'yi dene.** Tek bir ağırlık ortalaması, sıfır çıkarım maliyeti; bizde her seferinde fine-tune edilmiş uç noktayı geçti.
11. **Önerilen fikirleri önce ucuz bir tavan ölçümüyle sına.** POD tabanlı yöntemin en iyi durumda bile modelimizi geçemeyeceğini tek bir izdüşüm hesabı gösterdi.
12. **Paketlemeyi test et.** İki gönderimiz eksik bir klasör yüzünden sıfır aldı. Açılmış arşivden soğuk başlatma ve resmi Docker imajında çalıştırma testi dakikalar sürer.
13. **Olumsuz sonuçları kaydet, ama yeni bilgi gelince yeniden aç.** "Kapandı" dediğimiz Time ve aralık genişliği eksenleri, yeniden açıldıklarında tek gönderide +0.13 getirdi.

## 14. Gönderi geçmişi

| sürüm | ne değişti | final |
|---|---|---|
| v12 | o günkü zincir (eski test seti, sonradan geçersiz) | 82.603 |
| — | iki paket, eksik klasör | 0.000 |
| v17 | olgun post-processing zinciri + eğitilmiş başlık | 78.867 |
| v18 | 3 tohumlu başlık çorbası | 78.911 |
| sonda k = 1.4 ve k = 0.7 | yalnızca aralık genişliği | 78.842 / 78.136 |
| v21 | u kanalı gecikmesi 2 → 1 | 79.003 |
| E6 | metriğe hizalı tam fine-tune + WiSE-FT | 79.113 |
| E7gk | float16 çıktı, GPU'da aralık hesabı, gizli sete göre aralık genişliği | 79.242 |
| **E16** | **FNO + boosting'li CNO karışımının FNO'ya damıtılması, yeni modele göre sabitler** | **79.406** |

E16'nın alt skorları: Rel-L2 94.09, TKE 76.97, MVPE 93.00, Time 90.94, SPS 37.35.

## Kapanış

İlk 10'a giremedik. Baştan başlasaydık sırayı değiştirirdik:
1. İlk gün organizatörlerin değerlendirme sayfalarını okur, metriği ayrıştırır ve loss'u ona hizalardık.
2. İlk hafta kitteki üç modelin hatalarını birbirleriyle karşılaştırırdık, yalnızca tek tek doğruluklarını değil.
3. İkinci hafta yoğun veriyle tam fine-tune, WiSE-FT ve damıtma yapardık.
4. Post-processing zinciri ve ayrıntılı doğrulama süreci ancak bundan sonra gelirdi.

Bu yarışmada zamanımızın çoğu, yanlış hedefe göre eğitilmiş bir modelin etrafında çok özenli mühendislik yapmakla geçti. En büyük kazançlar ise sona bıraktığımız basit sorulardan geldi: Time neyi ölçüyor, hangi model farklı hata yapıyor?

Yarışmayı düzenleyen ve veriyi açık eden Westlake Üniversitesi AI4Science ekibine teşekkürler.
