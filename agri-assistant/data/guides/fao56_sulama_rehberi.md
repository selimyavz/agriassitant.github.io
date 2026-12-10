# FAO-56 Sulama Planlaması ve Su Dengesi Rehberi

## Referans Evapotranspirasyon (ET0) Hesabı
Bitki su ihtiyacını belirlemenin temel adımı referans çim yüzeyi evapotranspirasyonunun (ET0, mm/gün) hesaplanmasıdır. Meteoroloji istasyonundan sıcaklık, bağıl nem, 2 metre rüzgar hızı ve güneşlenme/radyasyon verileri alınabiliyorsa uluslararası standart olan FAO-56 Penman-Monteith eşitliği kullanılır. Yalnızca minimum ve maksimum hava sıcaklığı verisinin bulunduğu koşullarda ise enlem ve yılın gününe bağlı dış atmosferik radyasyonu (Ra) kullanan Hargreaves eşitliği güvenilir bir yaklaşımdır.

## Bitki Su Tüketimi (ETc) ve Gelişim Evreleri
Gerçek bitki su tüketimi `ETc = Kc × ET0` formülüyle hesaplanır. Bitki katsayısı (Kc) ürünün fenolojik gelişim evresine ve yaprak alan indeksine bağlı olarak değişir:
- **Ekim / Fide Dikimi (Başlangıç)**: Bitki örtüsü seyrektir, buharlaşma toprak yüzeyinden baskındır; Kc düşüktür (örneğin buğdayda ~0.35, domateste ~0.60).
- **Vejetatif Gelişim**: Kök ve yaprak alanı hızla artar; Kc yükselir (0.80-0.85).
- **Çiçeklenme ve Meyve/Dane Dolumu (Orta Dönem)**: Su tüketimi zirveye ulaşır; Kc maksimum değerini alır (domates ve buğdayda ~1.15).
- **Olgunlaşma / Hasat (Geç Dönem)**: Fizyolojik olgunlaşmayla terleme azalır; Kc belirgin biçimde düşer.

## Kök Bölgesi Su Dengesi: TAW, RAW ve Ks
Toprağın kök derinliği (Zr, metre) boyunca tutabileceği toplam alınabilir su kapasitesi `TAW = 1000 × (θFC - θWP) × Zr` eşitliğiyle milimetre cinsinden hesaplanır. Burada θFC tarla kapasitesini, θWP ise solma noktasını (m³/m³) ifade eder. Bitkinin verim kaybı ve su stresi yaşamadan tüketebileceği kolay alınabilir su miktarı `RAW = p × TAW` olarak tanımlanır; tükenme oranı `p` domates gibi hassas sebzelerde yaklaşık 0.40, buğday gibi tahıllarda ise 0.55 düzeyindedir. Kök bölgesi su tükenmesi (Dr) RAW sınırını aştığında su stresi katsayısı Ks < 1 olur ve bitki stoma kapatarak büyümeyi yavaşlatır.

## Efektif Yağış ve Derin Sızma (Deep Percolation)
Her yağışın tamamı kök bölgesinde depolanamaz; yüzey akışı ve derin sızma kayıpları düşüldükten sonra bitkinin kullanabildiği kısma efektif yağış (Peff) denir. Hafif yağışlarda efektif oran yüksekken, sağanak veya tarla kapasitesini aşan uygulamalarda fazla su kök bölgesinin altına sızar (derin sızma). Aşırı sulama ve kontrolsüz derin sızma yalnızca su israfına yol açmaz, aynı zamanda topraktaki çözünmüş nitrat azotunu kök bölgesinden yıkayarak besin kaybına neden olur.

## Sulama Sistem Randımanları ve Brüt Su Miktarı
Net sulama ihtiyacı, kök bölgesindeki eksikliği kapatmak için bitkiye ulaşması gereken su miktarıdır. Tarla başına uygulanacak brüt sulama suyu `Brüt = Net / Randıman` formülüyle belirlenir ve 1 dekar (1000 m²) alana 1 mm su vermek 1 m³ suya eşittir:
- **Damla Sulama (~%90 randıman)**: Buharlaşma ve sızma kaybı en düşüktür; suyu doğrudan kök bölgesine verir.
- **Yağmurlama Sulama (~%75 randıman)**: Rüzgar ve yaprak tutulumuna bağlı kayıplar vardır; tahıllarda ve geniş alanlarda yaygındır.
- **Salma / Karık Sulama (~%60 randıman)**: Yüzey akışı ve derin sızma kayıpları yüksektir; tuzluluk yıkaması dışında su kısıtı olan bölgelerde önerilmez.

## Sulama Zamanlaması ve Rüzgar Koşulları
Sulama mümkün olduğunca sabah erken saatlerde veya akşam serinliğinde yapılmalıdır. Öğle saatlerinde yüksek güneş radyasyonu ve düşük bağıl nem nedeniyle buharlaşma kayıpları artar ve yaprak yüzeyinde termal stres oluşabilir. Rüzgar hızı 4 m/s üzerine çıktığında yağmurlama sulama dağılımı bozulur ve sürüklenme kaybı yükselir; bu koşullarda yağmurlama ertelenmeli veya damla sulama tercih edilmelidir.
