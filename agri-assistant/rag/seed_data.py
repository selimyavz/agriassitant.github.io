"""Seed (tohum) bilgi tabanı.

`data/` altında indekslenecek doküman bulunamazsa RAG bu kayıtlarla otomatik doldurulur.
İçerikler FAO-56 / FAO Irrigation & Drainage Paper 33 (Yield response to water) ve
genel Türkiye tarım uygulamalarının kısa özetleridir; kaynak alanı buna göre etiketlenmiştir.
"""
from __future__ import annotations

from typing import Dict, List

SEED_DOCUMENTS: List[Dict[str, str]] = [
    {
        "source": "seed:fao56_ozet", "crop": "genel", "section": "Referans evapotranspirasyon",
        "text": "FAO-56 Penman-Monteith yöntemi referans çim yüzeyi için ET0'ı hesaplar. Bitki su tüketimi "
                "ETc = Kc x ET0 ile bulunur. Kc bitkinin gelişim evresine göre değişir: başlangıçta düşük, "
                "orta dönemde (çiçeklenme) en yüksek, geç dönemde yeniden düşüktür. Yalnızca sıcaklık verisi "
                "varsa Hargreaves eşitliği kullanılabilir.",
    },
    {
        "source": "seed:fao56_ozet", "crop": "genel", "section": "Kök bölgesi su dengesi",
        "text": "Toplam kullanılabilir su TAW = 1000 (θFC - θWP) Zr formülüyle hesaplanır. Bitkinin stres "
                "yaşamadan alabildiği kolay alınabilir su RAW = p x TAW'dır. Kök bölgesindeki tükenme RAW'ı "
                "aştığında su stresi başlar ve sulama yapılmalıdır. Tarla kapasitesini aşan su derine "
                "sızarak kaybolur ve azot yıkanmasına neden olur.",
    },
    {
        "source": "seed:sulama_sistemleri", "crop": "genel", "section": "Sulama randımanı",
        "text": "Damla sulamada uygulama randımanı yaklaşık %90, yağmurlama sulamada %75, salma (karık) "
                "sulamada %60 civarındadır. Brüt sulama suyu = net ihtiyaç / randıman. Bir dekara 1 mm su "
                "uygulamak 1 metreküp suya karşılık gelir. Sulama sabah erken veya akşam saatlerinde "
                "yapılmalı, öğle sıcağında buharlaşma kaybı yüksektir.",
    },
    {
        "source": "seed:tuzluluk", "crop": "genel", "section": "Tuzluluk ve EC yönetimi",
        "text": "Toprak elektriksel iletkenliği (EC) tuzluluğun göstergesidir. EC bitkinin tolerans sınırını "
                "aştığında gübreleme durdurulmalı ve yıkama sulaması yapılmalıdır. Yıkama suyu ihtiyacı "
                "sulama suyunun EC değeri ile bitkinin toleransına bağlıdır. Domates orta hassas, buğday "
                "tuzluluğa toleranslı bir bitkidir.",
    },
    {
        "source": "seed:fao33_domates", "crop": "domates", "section": "Domates su-verim ilişkisi",
        "text": "Domateste verim tepki katsayısı (Ky) yaklaşık 1.05'tir; su eksikliği verimi orantılı olarak "
                "düşürür. En hassas dönem çiçeklenme ve meyve tutumudur. Düzensiz sulama çiçek ucu "
                "çürüklüğü ve meyve çatlamasına neden olur. Damla sulama ile gübreli sulama (fertigasyon) "
                "önerilir; potasyum ihtiyacı meyve döneminde artar.",
    },
    {
        "source": "seed:fao33_bugday", "crop": "bugday", "section": "Buğday su-verim ilişkisi",
        "text": "Buğdayda verim tepki katsayısı (Ky) yaklaşık 1.0'dır. Başaklanma ve çiçeklenme su stresine en "
                "hassas dönemdir; bu dönemde bir sulama verimi belirgin artırır. Kardeşlenme döneminde "
                "orta düzey su eksikliği tolere edilebilir. Olgunlaşmada sulama kesilir.",
    },
    {
        "source": "seed:gubreleme", "crop": "bugday", "section": "Buğday azot yönetimi",
        "text": "Buğdayda fosfor ve azotun bir kısmı ekimle taban gübresi olarak (DAP) verilir. Kalan azot "
                "kardeşlenme sonu ve sapa kalkma başında üre veya amonyum nitrat ile bölünerek uygulanır. "
                "Aşırı azot yatmaya ve hastalıklara yol açar.",
    },
    {
        "source": "seed:gubreleme", "crop": "domates", "section": "Domates besin yönetimi",
        "text": "Domateste dikimde fosfor ağırlıklı taban gübresi, vejetatif dönemde azot, meyve döneminde "
                "potasyum ağırlıklı gübreleme yapılır. Kalsiyum eksikliği çiçek ucu çürüklüğüne neden olur. "
                "Yüksek pH'lı topraklarda amonyum sülfat gibi asidik karakterli gübreler tercih edilir.",
    },
]
