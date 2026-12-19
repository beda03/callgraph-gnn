# LTB: Python çağrı çözümlemesi için düzeltme istekleri

**Tarih:** 19.12.2026 · **İncelenen sürüm:** `c8c661f` (`feature/call-sites-dl-dataset`) · **Dosya:** `src/analysis/graph_extractor.py`, çağrı çözümleme bölümü (yaklaşık 780–985. satırlar)

## Özet

38 açık kaynak Python projesinde LTB'nin cevaplarını, testler çalışırken gerçekten çağrılan fonksiyonlarla karşılaştırdık. Test kodu dışında çalışan ve bir proje fonksiyonuna ulaşan 16 685 çağrı noktasında:

| LTB'nin cevabı | Nokta | Pay |
|---|---|---|
| doğru | 9 695 | %58,1 |
| yanlış | 247 | %1,5 |
| yok (`external` ya da `dynamic`) | 6 743 | %40,4 |

LTB cevap verdiğinde çoğunlukla haklı; eksik olan kapsam. Aşağıdaki 1–4. maddeler eksik kurallar, 5–8. maddeler hatalar.

| # | Konu | Tür | Etkilenen nokta | Basit kuralla doğru çözülen |
|---|---|---|---|---|
| 1 | `super().m()` | eksik kural | 317 | 290 (292 cevapta) |
| 2 | Miras alınan `self.m()` | eksik kural | 795 | 502 (511 cevapta) |
| 3 | `modul.f()` | eksik kural | 807 | 516 (517 cevapta) |
| 4 | Miras alınan `__init__` | eksik kural | 224 | en az 84 (84 cevapta) |
| 5 | Düz `f()` sınıfın metoduna bağlanıyor | hata | 34 yanlış cevap | |
| 6 | Aynı dosyada aynı adlı sınıflar | hata | 24 300 metodun 454'ü | |
| 7 | Modül ile aynı adlı sınıf karışıyor | hata | en az 2 yanlış cevap | |
| 8 | Çakışan düğüm kimliği | hata | 1 projede 1 kimlik | |

İlk dört madde birlikte yaklaşık 1 390 noktayı doğru çözer; doğru oranı %58'den yaklaşık %66'ya çıkar. "Basit kuralla" sütunu LTB'nin kendi grafı üzerinde kurulan bir denemeden geliyor, LTB'ye eklenmiş bir koddan değil. 4. maddede yalnız tek sınıf adayı olan noktalar sayıldı.

**Öncelik önerisi:** önce 5 ve 6 (yanlış bilgi üretiyorlar), sonra 1, 2, 3, 4, en son 7 ve 8.

## Örnek proje

Maddelerdeki örnekler `c8c661f` ile çalıştırıldı (`ltb analyze . --output graph.json --export-callsites sites.jsonl`).

```python
# pkg/base.py
class Base:
    def __init__(self, x):
        self.x = x
    def go(self):
        return 1

def helper():
    return 2
```

```python
# pkg/child.py
from pkg import base
from pkg.base import Base

class Child(Base):
    def go(self):
        return super().go()       # madde 1

class Parent2(Base):
    def inherited(self):
        return 3

class Child2(Parent2):
    def run(self):
        return self.inherited()   # madde 2

def use():
    base.helper()                 # madde 3
    Child(1)                      # madde 4
```

## Eksik kurallar

### 1. `super().m()` hiç çözülmüyor
- **Şu an:** `super().go()` → `external`.
- **Beklenen:** `Base.go`. Çağıranın sınıfından sonra, MRO'da `m`'yi tanımlayan ilk proje sınıfı.
- **Not:** `docs/CALL_SITES.md` bunu bilinen sınır olarak yazıyor ("learning targets"); yani bilinçli bırakılmış. Ölçüme göre kural yeterli, öğrenmeye gerek yok.
- **Dikkat:** gerçek MRO (C3) kullanılmalı. Denememizdeki iki yanlış da (mezzanine `core/models.py:283`, `pages/models.py:89`) çoklu kalıtımda basit soldan sağa aramadan geldi.

### 2. `self.m()` üst sınıfa bakmıyor
- **Şu an:** yalnız `dosya:Sınıf.m` aranıyor; metot üst sınıftaysa `external`.
- **Beklenen:** sınıfın kendisinden başlayıp MRO boyunca arama. Örnekte `self.inherited()` → `Parent2.inherited`.
- **Dikkat:** 795 noktanın 284'ünde isim projedeki üst sınıflarda metot olarak bulunmuyor (örneğin alanda tutulan fonksiyon); bunlar `external` kalmalı.

### 3. `modul.f()` çözülmüyor
- **Şu an:** "Known import" adımı `dosya:modul.f` arıyor, yani alıcıyı sınıf sayıyor. `base.helper()` → `external`.
- **Beklenen:** alıcı import edilmiş bir proje modülüyse o dosyanın en üst düzey `f`'i.
- **Kapsam:** `import a.b as c`, `from pkg import mod`, göreli import ve `a.b.f()`.
- **Sonraki adım:** 187 noktada ad o dosyada tanımlı bir fonksiyon değil (`__init__.py` üzerinden yeniden dışa aktarma ya da sınıf çağrısı). Yeniden dışa aktarma zinciri izlenirse bunların bir kısmı da çözülür.

### 4. `Sinif()` miras alınan kurucuya bağlanmıyor
- **Şu an:** yalnız sınıfın kendi `__init__`'i bulunuyor. `Child(1)` → `external`.
- **Beklenen:** MRO'daki ilk `__init__`, örnekte `Base.__init__`. Projede `__init__` yoksa `external` kalmalı.

## Hatalar

### 5. Metot içindeki düz `f()` aynı adlı metoda bağlanıyor
```python
from pkg.base import helper
class App:
    def helper(self):
        return helper()      # LTB: App.helper (rule=lexical). Doğrusu: pkg.base.helper
```
- **Neden yanlış:** Python'da metot gövdesi sınıfın adlarını görmez; `helper()` modül düzeyindeki ada gider. Kural Java/C# için doğru (kodda `BUG-06` notu), Python için değil.
- **Gerçek örnekler:** celery `app/base.py:514` (`gen_task_name`), `:638` (`setup_security`), `:958` (`bugreport`).
- **Dikkat, kuralı tümden kaldırmayın:** Python'da sınıf metoduna bağlanan 80 cevabın 46'sı doğru. Bunlar iki biçim:
  - sınıf gövdesinin kendisindeki çağrılar (pillow `TiffImagePlugin.py:402`: `__add__ = _delegate("__add__")`) — 26 nokta;
  - yerel takma adlar (pyfilesystem2 `walk.py`: `_scan = self._scan` ve sonra `_scan(...)`) — 20 nokta.

### 6. Aynı dosyada aynı adlı iki sınıfın metotları tek sınıfa bağlanıyor
```python
try:
    import json
except ImportError:
    class Req:                  # 4. satır
        def one(self): ...
else:
    class Req:                  # 8. satır
        def two(self): ...
```
- **Şu an:** `CLASS_CONTAINS` kenarlarında `one` da `two` da 8. satırdaki `Req`'e bağlanıyor.
- **Gerçek örnek:** celery `worker/request.py`; modül düzeyindeki `Request`'in metotları, `create_request_cls` içindeki yerel `Request`'e (742. satır) bağlanıyor.
- **Olası neden:** sınıfın yalnız dosya ve adla aranması. Satır aralığı ya da tam `qualname` ayırt eder.
- **İlgili:** yeniden tanımlanan metotların (`@overload`) bir kısmında `CLASS_CONTAINS` kenarı hiç yok.
- **Önem:** 1, 2 ve 4. maddeler bu kenarlara dayanacak, önce bu düzeltilmeli.

### 7. Modül, içindeki aynı adlı sınıfla karışıyor
- **Örnek:** `from . import Image` sonrasında `Image.frombytes(...)` → LTB `Image` sınıfının `frombytes` metodunu veriyor; doğrusu modülün `frombytes` fonksiyonu.
- **Gerçek örnek:** pillow `BdfFontFile.py:73`, `PcfFontFile.py:218`.
- **Beklenen:** import edilen ad modülse önce modülün fonksiyonları. 3. madde yapılırken birlikte çözülebilir.

### 8. Farklı `EXTERNAL` düğümlere aynı kimlik
- mezzanine'de `_` ve `$` adlı iki düğümün kimliği de `external__`. Ad temizlenirken (`re.sub(r'[^0-9A-Za-z_.]', '_', ...)`) farklı adlar aynı metne dönüşüyor.

## Kapsam dışı

- **Nesne türü takibi** (`self.x.m()`, `parametre.m()`, `degisken.m()`): çözülmeyen noktaların çoğu burada, ama ayrı ve büyük bir iş. Yapılacaksa önce konuşalım; araştırmamız bu çağrıları öğrenmeyle çözmeyi inceliyor.
- **Alt sınıfta ezilen `self.m()`:** 164 yanlış `self` cevabında çalışan metot, nesnenin gerçek sınıfından geliyor. Statik olarak tek doğru cevap yok, hata sayılmamalı.

## Bizim için önemli olanlar

1. **`c8c661f` silinmesin, geçmişi değiştirilmesin** (rebase, force push). Mevcut veri seti ve makale bu commit'e bağlı. Düzeltmeler üstüne yeni commit olarak gelsin.
2. **`call_sites[]` biçimi değişmesin** (`docs/CALL_SITES.md`). Yeni kurallar `rule` alanında yeni bir adla görünürse (örneğin `super`, `inherited`, `module`, `inherited_constructor`) etkilerini ayrı ölçebiliriz.
3. **Emin olunmayan yerde cevap verilmesin.** Birden çok hedef olasıysa `external` kalması yanlış cevaptan iyi.
4. Her madde için yukarıdaki örneklerden birer test yeterli.
5. **Kurallar 38 projemize bakılarak ayarlanmasın;** yoksa aynı projelerde yapılan ölçüm olduğundan iyi çıkar.
6. Bittiğinde commit özetini iletin. Veri setini yeni sürümle yeniden üretip önce ve sonrasını ölçeriz.
