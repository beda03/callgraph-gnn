# Devam planı: GNN nerede işe yarıyor?

**Durum:** öneri, 20.12.2026; 20.12 23:10'da İnceleme 14'e göre güncellendi (Bedia'nın isteğiyle, dört değişiklik). 21.12 00:45: Soru A'ya B'deki gibi 1,5 puan sınırı eklendi ve A'nın PyCG'siz okunduğu yazıldı (Bedia'nın kararı, bulgu 52). Bedia onaylamadan hiçbir koşu başlamaz. Hazırlayan: denetimci oturumu. Uygulayan: yazıcı. Ana plan `docs/yapilacaklar.md` olarak kalır; onaylanan aşama oraya taşınır.

**Neden:** Bugünkü sonuç "PyCG varken GNN'in basit kuralı geçtiği gösterilemedi". İnceleme 14 iki şey daha buldu (`docs/inceleme.md`, bölüm 19, bulgu 47–50):
- PyCG'siz +7,2 zayıf bir kurala karşı. Aynı adaylarda, GNN'in de gördüğü bilgileri (argüman uyumu, sınıf ilişkisi) kullanan **güçlü kural** %63,7; GNN %63,3.
- PyCG varken aynı kural %82,1: (d)'den +2,2 (+1,0 / +4,0). GNN %81,7.

Bu yüzden iki ana soru:
1. Öğrenen modelin kazancı gerçek mi, nereden geliyor: kuraldan, metinden, graftan?
2. GNN neden geçemiyor, ne eklenirse geçebilir? Eldeki kanıt: grafta değer akışı yok, model projeye özgü öğreniyor (eğitim projelerinde %93, testte %81), öğrendiği şey kuralla yazılabiliyor.

Yan soru: tek cevap yerine hedef listesi vermek daha mı doğru?

## Sıra

| Aşama | İş | Yeni eğitim | Bilgisayar süresi | Devam koşulu |
|---|---|---|---|---|
| 0 | Makaleyi ve sunumu teslim edilebilir hale getirmek | yok | – | bitmeden 1'e geçilmez |
| 1 | Güçlü kural; PyCG'siz, grafsız model | 45 | en çok ~80 dk | her sonuçta raporlanır |
| 2 | Tür ve değer akışı: ön ölçüm | yok | dakikalar | her sonuçta raporlanır |
| 3 | Yeni projelerde doğrulama | yok | projeler ~2,5 saat, gömmeler ~30 dk (tahmin) | her zaman; neyin sınanacağı 1 ve 2'ye bağlı |
| 4 | Tür ve değer akışlı model | evet | sonra hesaplanır | 2'nin eşiği geçilirse |
| 5 | Hedef listesi | yok | dakikalar | en sona; 1–4'ten bağımsız |

Süreler bilgisayarın çalışma süresi; kod yazma ve denetim ayrı. Eğitim süresi Adım 6'dan (30 eğitim 54 dk), proje süresi Aralık koşusundan (38 proje, toplam 195 dk, 4 iş birden).

Eski numaralar (İnceleme 14'te geçenler): eski Aşama 2 → 3, eski 3 → 5, eski 4a → 2, eski 4b → 4.

Tür ve değer akışı yeni projelerden önce: eğitim istemiyor, modele yeni bilgi veren tek yol bu. Sonucu yeni projelerde aynı anda sınanır. Hedef listesi en sonda: iki ana sorudan hiçbirine cevap vermiyor.

**Zaman azsa yalnız 0, 1 ve 2 yapılır.** 3, makaledeki her kesin cümlenin dayanağı. 4 ve 5 dersten sonraya kalabilir.

## Her aşamada geçerli kurallar

- Ölçüt, denenecek ayarlar ve "olumsuz sonuç" tanımı koşudan önce buraya yazılır. Sonuç ne çıkarsa çıksın raporlanır.
- Mevcut 38 projenin hataları okundu, güçlü kural da onlara bakılarak yazıldı. Onlarda bulunan her yeni şey **keşif** sayılır; kesin cümle yalnız Aşama 3'ün yeni projelerinden gelir.
- **Karşılaştırmanın kuralı güçlü kural.** (d) ve PyCG'siz eski kural yan sonuç olarak verilir. Bir model ancak aynı adaylarda ve aynı bilgiyle çalışan en iyi kuralı geçerse "geçti" denir.
- Adım 4'ün "geçti" ölçütü ve makaledeki ana sonuç değişmez; güçlü kural ona eklenir, onun yerini almaz.
- Ayarlar, tek iş parçacığı, LTB `c8c661f`, PyCG 1.0.0 aynı kalır.
- Her koşudan önce denetimci kuralı ve kodu, sonra sonucu denetler.

## Aşama 0. Önce teslim

- [x] Sunumdaki bulgu 46 düzeltildi (20.12 23:45, yazıcı; denetim bekliyor)
- [x] Makale derlendi, 4 sayfaya sığıyor (20.12 23:50: 3 sayfa, son sayfada yarım sütun boş; iki `\todo` duruyor)
- [ ] Ad, öğrenci no, kod adresi yazıldı; LTB'nin nasıl paylaşılacağına karar verildi
- [ ] Bedia 60 hatadan 12'sini okudu — **ertelendi** (Bedia, 21.12: "şimdilik es geç")
- [ ] Teslim ve sunum tarihleri buraya yazıldı — **ertelendi** (Bedia, 21.12: "şimdilik es geç")
- [ ] Bulgu 47 ve 49 için karar: güçlü kural makaleye "sonuçlar görüldükten sonra" notuyla girecek mi? — **ertelendi** (Bedia, 21.12: "şimdilik es geç")

## Aşama 1. Kazanç gerçek mi, nereden geliyor?

**Bugünkü durum (6 743 nokta, keşif):**

| Yöntem | PyCG yok | PyCG var |
|---|---|---|
| Eski kural ((d)'nin sırası) | %56,1 | %79,9 |
| Doğrusal sıralayıcı (aynı çift öznitelikleri, eğitim katlarından) | %61,5 | %80,9 |
| Güçlü kural | %63,7 | %82,1 |
| Metin modeli | eğitilmedi | %81,8 |
| GNN | %63,3 | %81,7 |

**Güçlü kural** (bugünden sabit; adaylar arasında sırayla):
1. PyCG varsa önce onun hedefleri.
2. Arity adayları en sonda.
3. `super().m()`: üst sınıflardaki aday önce. `self.m()` / `cls.m()`: önce çağıranın kendi sınıfı, sonra üst sınıfları, sonra alt sınıfları, en son öbürleri.
4. Çağrının argümanlarını kabul eden aday önce (`candidates.arity_fits`).
5. Başka bir nesnede `x.m()`: çağıranın kendi sınıfında olmayan aday önce.
6. Kalan eşitlik: (d)'nin import yakınlığı (`baselines.Proximity`).

Sınıf ilişkisi `features.py`'deki gibi satır aralığından ve INHERITS kenarlarından; çağrı biçimi `call_sites[]`'ın `callee_kind` ve `callee_obj` alanlarından. Hepsi statik.

**Yapılacak**
- Güçlü kural `baselines.py`'de yeni bir yöntem olarak, PyCG'li ve PyCG'siz. Testli. Bağımsız hesapla aynı olmalı: %63,65 ve %82,10 (İnceleme 14).
- Doğrusal sıralayıcı: çift öznitelikleri ve yakınlık, ağırlıklar yalnız eğitim katlarından. Yalnız betimleyici; kural ile model arasındaki basamağı gösterir.
- `pycg_free_text`: GNN ile aynı adaylar ve girdiler, graf katmanı yok. Öğrenme hızı ve dropout, Adım 4'ün metin modeli için seçtikleri. Tohum 13–18, 30 eğitim.
- `pycg_free` GNN'i: tohum 16–18 eklenir, 15 eğitim. 13–15 zaten var.
- Her model altı tohumun ortalamasıyla karşılaştırılır. Makaledeki %63,3 (üç tohum) değişmez.
- Her modelin eğitim projelerindeki Top-1'i de raporlanır (ezber ölçüsü; bugün GNN %93,0'a %80,9).

Neden 15 değil 45 eğitim: aynı GNN'i yeniden eğitmek sonucu 1,25 puana kadar oynattı. Üç tohumla graf farkı bu gürültüye karışır. Aynı tohum tek iş parçacığında birebir aynı modeli verdiği için tekrar, yeni tohum ister.

**Okuma kuralı.** İki soru ayrı okunur; her sonuç bir satıra düşer.

*Soru A: hangi model güçlü kuralı geçiyor (PyCG'siz)?* "Geçiyor": model − güçlü kural farkının %95 aralığı hem 6 743 hem 6 006 noktada 0'ın üstünde **ve** fark en az 1,5 puan (aynı ayarlı modeller arasındaki gürültü sınırı; bulgu 40, 52). Aralık 0'ın üstünde ama fark 1,5'in altındaysa "geçtiği gösterilemedi" denir ve aralıkla birlikte raporlanır. PyCG'li modellerin güçlü kurala karşı farkı ve eski kurala karşı farklar yan sonuç.

| Sonuç | Anlamı | Aşama 3'te sınanan |
|---|---|---|
| İkisi de geçmiyor (bugünkü beklenti: GNN −0,3) | Öğrenilen kazanç birkaç kurala indirgenebiliyor | yalnız kurallar |
| Yalnız metin modeli geçiyor | Kural dışı bir kazanç var, graf gerekmiyor | kurallar + metin modeli |
| GNN geçiyor (metin geçse de geçmese de) | Kural dışı bir kazanç var | kurallar + GNN (metin de geçiyorsa o da) |

*Soru B: graf katkı veriyor mu?* GNN − metin farkının aralığı iki grupta da 0'ın üstünde **ve** fark en az 1,5 puan ise "graf katkı veriyor". Değilse, aralık ve fark ne olursa olsun, "gösterilemedi". Sonuç her durumda raporlanır; "gösterilemedi" iken graf cümlesi yazılmaz.

**Kabul:** güçlü kural, altı tohum ortalaması ve yeni deneme için testler; 13–15 tohumlu GNN tahminleri kayıtlılarla aynı; rapor iki nokta grubunu ayrı veriyor; güçlü kural koşudan önce kodda ve testte sabit.

**Makaleye etkisi:** tabloya iki satır (güçlü kural, metin modeli), bir iki cümle.

**Yazıcının kod kararları (21.12, koşudan önce; denetim bekliyor).** Kod: `pipeline/baselines.py` (`StrongRule`, yöntem adı `strong`), `pipeline/gain.py`; testler `tests/test_strong_rule.py`, `tests/test_gain.py`.
- *Çağrı biçimi* **(tercih)**: `super` = `callee_kind == 'super'`; `self` = `callee_kind == 'self'` ya da `callee_kind == 'attribute'` ve `callee_obj == 'cls'`; başka nesne = öbür `attribute`'lar (`self.x.m()` dahil); geri kalanı (`name`, `dynamic`, `getattr`) biçim kuralı almaz. Üst ve alt sınıf geçişli (INHERITS boyunca); `super()`'de önce bütün üst sınıflar, aralarında (d)'nin sırası.
- *Güçlü kuralın sınaması:* bağımsız hesapla aynı: PyCG'li %82,10 (6 006'da %89,54), PyCG'siz %63,65 (%70,35). Bu yeni bir sonuç değil, İnceleme 14'ün sayısı.
- *Doğrusal sıralayıcı* **(tercih)**: puan = biçime göre ayrı ağırlık × 12 çift özniteliği (4 biçim, 48 ağırlık); kayıp modellerinki gibi liste kaybı ("hiçbiri" seçeneği yok), L2 1e-3, sıfırdan L-BFGS; eğitim: rotasyonun eğitim katlarındaki B noktaları (main + test kodu), doğru adayı olanlar; doğrulama katında seçim yok. Eşitlikte (d)'nin sırası. Güven puanı yok; yalnız sıralama metrikleri.
- *Ezber ölçüsü* **(tercih)**: her rotasyonda, o rotasyonun eğitim projelerindeki değerlendirme türü (main) noktalarda Top-1; beş rotasyon havuzlanır (bir nokta üç kez sayılır). Altı (ya da üç) tohumun ortalama olasılığıyla. Adım 4'ün PyCG'li modelleri için kayıtlı modellerden, yeniden eğitim yok.
- *B sorusu* **(tercih, yorum)**: "fark en az 1,5 puan" iki nokta grubunun ikisinde de aranıyor.
- *A sorusu:* PyCG'siz okunur (H3 de PyCG'siz). PyCG'li model − güçlü kural farkları yan sonuç (üç tohum, yeniden eğitim yok).
- *13–15 kontrolü:* kayıtlı modellerin tahminleri (ilk cevap ve güven) kayıtlılardan tek noktada bile farklıysa koşu eğitimden önce durur.
- *Süre:* 45 eğitim (~80 dk) + kayıtlı modellerle çıkarım (prova ile ölçülecek). "Graftan mı metinden mi bilinmiyor" cümlesi yerini cevaba bırakır.

## Aşama 2. Tür ve değer akışı: ön ölçüm (eğitim yok)

**Neden:** GNN'in grafında bir değişkenin değerinin nereden geldiği yok. PyCG'nin üstünlüğü burada: `f()` biçimindeki 1 119 noktanın yalnız 150'sinde doğru hedef aynı isimli, PyCG 993'ünde hedefi değişkeni izleyerek buluyor. Okunan 60 hatanın 21'ini tür bilgisi çözerdi. Bu bilgi kuralla bulunamıyorsa modele verilecek bir şey de yok; önce bu ölçülür.

**Güçlü kuralın bugünkü yanlışları (PyCG var):** 1 207; 105'inde doğru hedef aday değil. 6 006 noktada 628 (62'si aday değil): 417 `x.m()`, 121 `f()`, 52 `self.m()`, 29 dinamik.

**Yapılacak**
- Basit, statik kurallarla çıkarılır:
  - *tür:* `x = Sinif()`, `self.x = Sinif()` (`__init__` ve öbür metotlar), tür açıklamaları, dönüş türü açıklamaları;
  - *değer akışı:* `f = g`, `f = obj.m`, `f = self.m`; varsayılan argüman; bir parametre için, çağıranı çağıran noktalarda o parametreye geçirilen fonksiyon ya da sınıf (bir seviye).
- Ölçülür, PyCG'li ve PyCG'siz ayrı: kaç noktada bilgi bulunuyor, ne kadar doğru, güçlü kuralın yanlışlarından kaçını düzeltiyor, doğrularından kaçını bozuyor. Tür ve değer akışı ayrı ayrı da.
- "Güçlü kural + tür/değer akışı": bulunan bilgiyle uyumlu aday önce, sonra güçlü kuralın sırası.
- **Devam eşiği (Aşama 4 için):** "güçlü kural + tür/değer akışı", güçlü kuralı PyCG'li ya da PyCG'siz durumda net **en az 135 noktada (2 puan)** geçerse Aşama 4 yapılır. Geçmezse aşama kapanır ve ölçüm raporlanır: bu bilgi kuralla da çıkmıyorsa GNN'e eklemenin bir dayanağı yok.

**Kabul:** kurallar yalnız `graph.json` ve kaynak kodu okuyor (etiket ve çalışma zamanı dosyası yok, testli); eşik ölçümden önce burada yazılı; düzeltilen ve bozulan noktalar ayrı sayılıyor; Aşama 3'ten önce kural donduruluyor.

## Aşama 3. Yeni projelerde doğrulama

**Sınananlar (hepsi dondurulmuş, eğitim ve seçim yok):**
- **H1 (her zaman):** PyCG'li güçlü kural − (d). Doğrulanırsa, eğitimsiz bir kuralın PyCG + isim eşleştirmeyi geçtiği yeni projelerde de gösterilmiş olur.
- **H2 (her zaman):** PyCG'siz güçlü kural − PyCG'siz eski kural.
- **H3 (Aşama 1'de bir model güçlü kuralı geçtiyse):** o model − güçlü kural, PyCG'siz.
- **H4 (Aşama 2'de eşik geçildiyse):** güçlü kural + tür/değer akışı − güçlü kural.

**Kaç proje?** Bugünkü veriden yeniden örneklenerek hesaplanan, H1'i iki nokta grubunda birden gösterebilme olasılığı:

| H1'in gerçek farkı | 10 proje | 15 proje | 20 proje | 30 proje |
|---|---|---|---|---|
| 2,2 puan (bugünkü) | %40 | %62 | %78 | %94 |
| 1,1 puan (yarısı) | %8 | %9 | %12 | %20 |

Hedef **30 başarılı proje**, alt sınır 20. Yeni projelerde etki genelde küçülür; yarıya inerse 30 proje de yetmez, bu da raporda yazılır. Aralık koşusunda 46 projeden 38'i başarılıydı, ama o liste çalışan testleri olsun diye seçilmişti. Bu yüzden yaklaşık 45 aday hazırlanır.

**Yapılacak**
1. Seçim kuralı yazılır, sonra liste çıkarılır: DyPyBench'te yok, izinli lisans, ağırlıkla Python, `pytest` ile test ediliyor, 18.01.2023'e kadar commit'i var, mevcut projelerin çatalı değil. Uygun projelerden sabit tohumla rastgele sıra çekilir. Liste koşudan önce dondurulur.
2. `batch.py --manifest <yeni liste> --work ~/dl_work/v3-yeni`, sıradan gidilerek 30 başarılı projeye kadar. Düşürme kuralları aynı.
3. Aday üretimi ve PyCG. Gömmeler yalnız H3 sınanacaksa.
4. **Eğitim ve seçim yok.** Kurallar Aşama 1 ve 2'de dondurulan haliyle. H3'te Aşama 1'in kayıtlı modelleri (5 rotasyon × 6 tohum = 30) dondurulur, olasılıkları ortalanır.
5. Test bir kez koşulur.

**Okuma kuralı**
- *Doğrulandı:* farkın %95 aralığı (projeler yeniden örneklenerek) bütün noktalarda ve hedefi test kodu dışında olan noktalarda 0'ın üstünde. Her H ayrı okunur.
- Yoksa "yeni projelerde doğrulanamadı" yazılır; 38 projedeki keşif sayısının yanında bu da verilir.
- *Yan sonuçlar (betimleyici):* GNN − güçlü kural, PyCG varken; GNN − metin; eski kurallara karşı farklar.

**Riskler**
- Çok proje düşerse: liste aynı kuralla ve aynı rastgele sırayla uzatılır. 20'nin altında kalırsa sonuç yine verilir, gücünün düşük olduğu yazılır.
- UniXcoder bu projeleri ön eğitimde görmüş olabilir; sınır olarak yazılır (yalnız H3'ü etkiler).
- Bu projeler bir kez açılır. Aşama 4'ün modeli ya da sonradan yazılan bir kural burada sınanamaz; onlar için başka yeni projeler gerekir.

**Kabul:** liste, kurallar ve H'ler sonuçtan önceki tarihle kayıtlı; kural kodunun commit'i ve model dosyalarının özetleri (SHA-256) testten önce yazılı; denetimci sayıları bağımsız hesaplıyor.

## Aşama 4. Tür ve değer akışlı model

Yalnız Aşama 2'nin eşiği geçilirse.

- Çağrı noktasından türün sınıfına `HAS_TYPE` kenarı; değişkenden ona atanan ya da geçirilen fonksiyona `FLOWS_TO` kenarı; "aday bu sınıfta ya da üst sınıfında mı", "aday değer akışıyla bulunan mı" öznitelikleri.
- **Zorunlu karşılaştırma: "güçlü kural + tür/değer akışı".** O olmadan kazanç modele yazılamaz, çünkü aynı bilgiyi kural da kullanabilir.
- Modeller: metin + tür ve GNN + tür, aynı tohumlar. Grafın katkısı Aşama 1'in B sorusuyla okunur.
- Ezber ölçüsü (eğitim projelerinde Top-1) her modelde raporlanır.
- Kesin sonuç için Aşama 3'te kullanılmamış yeni projeler gerekir.

## Aşama 5. Tek cevap yerine hedef listesi

**Bugünkü durum (6 743 nokta, yeni hesap; güçlü kural henüz yok):**

| İlk kaç aday | Ortalama liste boyu | Doğru hedeflerden en az biri: kural (d) / GNN | Görülen hedeflerin hepsi: kural (d) / GNN |
|---|---|---|---|
| 1 | 1,00 | %79,9 / %81,7 | %72,4 / %73,8 |
| 2 | 1,58 | %90,7 / %91,9 | %84,8 / %86,2 |
| 3 | 1,95 | %92,9 / %93,7 | %88,3 / %89,6 |
| PyCG'nin kendi listesi | 1,38 (cevap verdiği noktalarda 1,70) | %80,4 | %79,0 |

İkinci adayı eklemek iki yöntemde de 10 puandan fazla kazandırıyor. Yöntemler arası fark ise yaklaşık 1 puan; **burada GNN'in öne geçmesini beklemiyorum.** Asıl kazanç, çıktının biçiminde.

**Yapılacak**
1. Kayıtlı modellerden her adayın olasılığı yeniden hesaplanır (eğitim yok).
2. Model liste boyunu noktaya göre seçer: olasılıklar bir eşiğe ulaşana kadar aday eklenir. Eşik doğrulama katında, ortalama liste boyu 1,5 olacak biçimde seçilir.
3. Güçlü kural aynı ortalama boyda liste verir; (d) yan sonuç.
4. Liste cevapları LTB grafına eklenir, kenar recall'u ve precision'ı ölçülür.

**Okuma kuralı**
- *Model daha iyi liste veriyor:* görülen hedeflerin hepsini içeren nokta payında model − güçlü kural aralığı iki grupta da 0'ın üstünde ve fark en az 1,5 puan.
- *Kenar seviyesi:* LTB + liste, PyCG ile (recall %85,2, precision %73,6) karşılaştırılır. "Daha iyi" yalnız ikisinde de geride değilse ve birinde öndeyse denir.

**Sınır:** etiketler yalnız testlerin ulaştığı hedefleri içeriyor. Listedeki geçerli ama görülmemiş hedef yanlış sayılır; precision alt sınırdır.

**Kabul:** iki yöntemin ortalama liste boyu eşit (±0,05); kütüphane noktaları precision'a dahil; eşik test katından seçilmiyor.

## Bedia'nın kararları

1. Teslim ve sunum tarihi ne? Kaç aşamaya yer olduğunu bu belirler.
2. Aşama 1 onaylanıyor mu (güçlü kural, 45 eğitim, en çok ~80 dk)?
3. Aşama 2 onaylanıyor mu (eğitim yok)?
4. Aşama 3 makaleye mi girecek, dersten sonraya mı kalacak? 30 proje ~2,5 saat.
5. Güçlü kural makaleye şimdi, "sonuçlar görüldükten sonra" notuyla girsin mi (bulgu 47, 49)?
6. Aşama 4 ve 5 şimdilik beklesin mi? Öneri: evet.

## Ne beklenmeli?

Bugünkü sayılarla en olası sonuç: Aşama 1'de modeller güçlü kuralı geçmiyor; makalenin cümlesi "öğrenen modelin kazancı birkaç statik kurala indirgenebiliyor; o kurallar PyCG + isim eşleştirmeyi de geçiyor" olur, Aşama 3 bunu yeni projelerde sınar. Projenin ilerleyebileceği yer Aşama 2: tür ve değer akışı kuralla bile bir şey kazandırmıyorsa, bu verideki GNN'e eklenecek bilgi de yok demektir ve bu da raporlanır. PyCG varken modelin üstünlüğünün gösterilemediği sonucu her durumda kalır.

## Sayıların kaynağı

Kural, GNN ve PyCG'siz sayılar: `docs/inceleme.md`, bölüm 15 ve 17. Güçlü kural, doğrusal sıralayıcı, eğitim–test farkı, güçlü kuralın yanlışları ve H1 güç tablosu: bölüm 19 (İnceleme 14) ve bu güncelleme; denetimcinin scratchpad hesabı, yazıcı ya da başka biri henüz yeniden hesaplamadı. Hedef listesi tablosu kayıtlı tahminlerden, İnceleme 14'te bir kez daha hesaplandı. Güç tablosu yeni projelerin bugünkülere benzediğini varsayar.
