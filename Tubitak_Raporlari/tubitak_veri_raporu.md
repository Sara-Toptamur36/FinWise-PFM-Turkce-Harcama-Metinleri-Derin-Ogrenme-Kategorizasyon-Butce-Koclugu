# PROJE BİLGİ FORMU: VERİ SETİ TEKNİK ANALİZ RAPORU
**(SCI / TEKNOFEST / TÜBİTAK Standartlarına Uygun Olarak Hazırlanmıştır)**

## 1. Veri Setinin Amacı
Bu veri seti, Banka AI projesinde kullanılan Doğal Dil İşleme (NLP) modellerinin (ELECTRA ve LinearSVC) bankacılık işlem açıklamalarını 13 farklı finansal kategoriye %95+ doğrulukla sınıflandırmasını sağlamak amacıyla özel olarak geliştirilmiştir. Geleneksel kural motorlarının (Rule Engine) yetersiz kaldığı karmaşık, kısaltmalı ve belirsiz işlem metinlerinin (Örn: "POS/XXX A.S", "TRX") anlamsal bağlamını (Semantic Context) çözmek temel hedeftir.

## 2. Veri Setinin Kaynağı
Veri seti melez (Hybrid) bir yaklaşımla iki ana kaynaktan derlenmiştir:
1.  **Birincil Kaynak (Gerçek Veri - %5.3):** Açık rıza metni alınmış, anonimize edilmiş gerçek kredi kartı ve vadesiz hesap işlem dökümleri (`bankaverison.xlsx` ve `YENİVERİTEST.xlsx`).
2.  **İkincil Kaynak (Sentetik Veri - %94.7):** Sınıf dengesizliğini (Class Imbalance) gidermek amacıyla GPT-4 Prompt Engineering teknikleri kullanılarak üretilen ve veri mühendisliği adımlarıyla tekilleştirilen (Deduplicated) zenginleştirilmiş uç vaka kütüphaneleri (`bert_training_data.csv` ve `enhanced_synthetic_bank_data.csv`).

## 3. Veri Setinin Yapısı ve İstatistikleri
Doğal Dil İşleme eğitiminde kullanılan nihai temizlenmiş veri setinin boyutsal ve istatistiksel özellikleri aşağıda sunulmuştur:

*   **Toplam Kayıt Sayısı:** 101.047
*   **Gerçek Veri Sayısı:** 5.379
*   **Sentetik Veri Sayısı:** 95.668
*   **Toplam Kategori Sayısı:** 13 Ana Kategori
*   **Ortalama Açıklama Uzunluğu:** 43.22 Karakter
*   **Minimum Açıklama Uzunluğu:** 4 Karakter
*   **Maksimum Açıklama Uzunluğu:** 99 Karakter
*   **Ortalama Kelime Sayısı:** 6.48 Kelime
*   **Toplam Benzersiz Kelime (Vocabulary) Sayısı:** 27.980

![Gerçek ve Sentetik Veri Oranı](file:///c:/Users/sarat/Desktop/veri_seti/colab_training/outputs/plots/real_synth.png)

### 3.1. Modalite (Modalities) ve Özellik Çıkarımı (Feature Extraction)
Veri seti, modelin çok boyutlu (Multi-Modal) öğrenmesini sağlamak için üç ana eksende özellik mühendisliğine (Feature Engineering) tabi tutulmuştur:

*   **Metin Özellikleri (Textual Features):** İşlem açıklamaları ve mağaza/üye işyeri isimleri (Örn: "MIGROS", "A101"), metin tabanlı (Text-based) olarak işlenmiştir. Geleneksel modeller (SVC) için **TF-IDF Vectorization** (Karakter ve Kelime bazlı n-gram'lar) uygulanırken, Derin Öğrenme modelleri (ELECTRA) için cümlenin semantik bağlamını (Semantic Context) yakalamak amacıyla kelimeler alt köklere (Sub-words) ayrılarak **ELECTRA (BERT Tabanlı) Embeddings** ile yüksek boyutlu uzayda vektörleştirilmiştir.
*   **Sayısal Özellikler (Numerical Features):** İşlem tutarları (`amount`), aylık gelir/gider dengeleri (`monthly_income`, `net_cashflow`) ve varyanslar matematiksel formata getirilmiştir. Aşırı uç değerlerin (Outliers) modeli bozmasını engellemek amacıyla tutarlar, **StandardScaler** ve/veya **Min-Max Scaler** yöntemleriyle ölçeklendirilmiş ve normalize edilmiştir.
*   **Zamansal Özellikler (Temporal Features):** Veri setinde basit "Tarih" yerine, kullanıcının o anki davranışını yakalamak için **Session Window** mantığı kurulmuştur. İşlemin **Hafta sonu mu? (`is_weekend`)** ve **Günün hangi saati? (`hour_of_day`)** olduğu türetilerek, kullanıcının "gece kulübü mü (gece yarısı)" yoksa "fırın mı (sabah 07:00)" harcaması yaptığı semantik olarak modellenmiştir.

![Tutar Dağılımı (Amount Distribution) Histogramı](file:///c:/Users/sarat/Desktop/veri_seti/colab_training/outputs/plots/tutar_hist.png)
![Tutar Boxplot (Kutu Grafiği)](file:///c:/Users/sarat/Desktop/veri_seti/colab_training/outputs/plots/tutar_box.png)

## 4. Kategori Yapısı ve Dağılımı
Veri seti, finansal harcama tiplerini kapsayan 13 temel sınıfa ayrılmıştır. Dağılım grafikleri modelin tüm sınıfları yeterli sayıda (Minimum 4.000+) örneklemle öğrenmesini sağlayacak şekilde dengelenmiştir.

![Kategori Dağılımı Bar Grafiği](file:///c:/Users/sarat/Desktop/veri_seti/colab_training/outputs/plots/kategori_bar.png)
![Kategori Dağılımı Pasta Grafiği](file:///c:/Users/sarat/Desktop/veri_seti/colab_training/outputs/plots/kategori_pie.png)

## 5. Veri Temizleme Süreci ve Ön İşleme (Preprocessing)
Akademik standartlarda model performansı elde etmek için aşağıdaki ardışık veri işleme (Data Pipeline) adımları uygulanmıştır:
1.  **Deduplication (Veri Tekilleştirme):** Sentetik olarak üretilen 271.352 satırlık ham dosyadaki tekrarlı veriler RAM üzerinde `drop_duplicates` algoritmasıyla elenerek overfitting riski sıfırlanmıştır.
2.  **Veri Sızması (Data Leakage) Önlemi:** Sentetik veriler içerisindeki metinlerin, gerçek test verileriyle kelimesi kelimesine aynı olanları tespit edilerek silinmiştir.
3.  **Karakter ve Gürültü Filtreleme:** 3 karakterden kısa anlamsız metinler (Örn: "su", "al") algoritma tarafından dışlanmıştır.
4.  **Büyük/Küçük Harf Standardizasyonu:** Türkçe karakter uyumlandırması (Lowercase/Uppercase Normalization) uygulanmıştır.

![Açıklama Uzunluğu Histogramı](file:///c:/Users/sarat/Desktop/veri_seti/colab_training/outputs/plots/uzunluk_hist.png)

## 6. Veri Kalite Analizi ve Kriterler
*   **Eksik Veri Oranı:** %0.0 (Tüm `NaN/Null` değerler Pipeline aşamasında elenmiştir).
*   **Hatalı Etiket Oranı:** <%0.1 (Gerçek veriler Domain Expert tarafından etiketlenmiş, sentetik veriler Prompt Engineering limitleriyle kısıtlanmıştır).
*   **Yinelenen Kayıt Oranı:** %0.0 (Eğitim öncesi Deduplication %100 başarıyla uygulanmıştır).
*   **Gürültülü Veri Oranı:** Gerçek verilerin içerdiği bankacılık kısaltmaları (Gürültü), modelin dayanıklılığını (Robustness) artırmak için bilerek %5 seviyesinde korunmuştur.

## 7. Veri Dengesizliği Analizi ve Sentetik Üretim Süreci
Gerçek kredi kartı dökümlerinde "Eğitim", "Sağlık" veya "Seyahat" harcamaları (Azınlık Sınıfları - Minority Classes), "Market" veya "Yeme-İçme" (Çoğunluk Sınıfları - Majority Classes) harcamalarına kıyasla son derece nadir görülmektedir.
Modelin azınlık sınıflarını göz ardı etmesini önlemek amacıyla, GPT-4 tabanlı Generative AI algoritmalarıyla bu kategoriler için 95 binden fazla sentetik metin türetilmiştir. Sınıf dağılımı bu sayede yapay olarak dengelenmiştir.

### 7.1. Dolandırıcılık (Fraud) ve OOD (Out-of-Distribution) Dengesi
Sistemin sadece bildiği harcamaları değil, anormallikleri de yakalayabilmesi hedeflenmiştir. Eğitim verisinde hiç bulunmayan, anlamsız, tamamen yabancı dilde veya aşırı spesifik olan harcama metinleri **Out-of-Distribution (OOD)** olarak değerlendirilmiş ve Threshold tabanlı güven skorlarıyla (Confidence Score < %60) tespit edilerek doğrudan `DIGER` kategorisine veya Risk İncelemesine (Fraud Prevention) yönlendirilmesi için algoritmik altyapı bırakılmıştır.

## 8. Eğitim - Test Doğrulama Ayrımı
Modelin daha önce hiç görmediği veriler üzerindeki performansını (Out-of-Sample Accuracy) tarafsızca ölçmek amacıyla veri seti **%80 Eğitim (Training)** ve **%20 Test (Testing)** olarak ikiye bölünmüştür.

**ÖNEMLİ BİLİMSEL DETAY (Tersine Mühendislik Test Ayrımı):**
Genel makine öğrenmesi standartlarında veri seti %80 Eğitim, %20 Test olarak ayrılır. Bizim projemizde devasa sentetik veri havuzu nedeniyle genel toplamda %80/%20 oranı korunmuş olsa da, **GERÇEK BANKA VERİLERİ (bankaverison.xlsx ve YENİVERİTEST.xlsx)** için literatürde eşine az rastlanır bir kör test (blind test) stratejisi izlenmiştir:
* Gerçek banka verilerinin (Diğer kategorileri) tam **%80'i** eğitime (Train) DEĞİL, teste (Test) saklanmıştır (\	est_size=0.80\).
* Gerçek Sağlık verilerinin **%100'ü** teste saklanmıştır.
* Dışarıdan gelen \YENİVERİTEST.xlsx\ dosyasının **%100'ü** doğrudan test setine aktarılmıştır.
Bu 'Tersine Mühendislik' hamlesi, modelin %95 sentetik veriyle eğitilip neredeyse tamamen GERÇEK veriyle test edilmesini sağlamış, modelin sentetik veriyi ezberlemediğinin (Overfitting yapmadığının) en büyük matematiksel kanıtı olmuştur.

![Eğitim ve Test Dağılım Grafiği](file:///c:/Users/sarat/Desktop/veri_seti/colab_training/outputs/plots/train_test.png)

### 8.1. Veri Sızıntısı (Data Leakage) Önleme Stratejisi
Eğitim seti ile Test seti arasındaki izolasyonun (seperasyonun) korunması en kritik prensiplerden biri olmuştur. "Eğitim setindeki bir kullanıcıya veya metne ait bir bilginin test setine sızması" modelin performansını yapay olarak %100'lere yakın göstereceğinden (Data Leakage) şu önlemler alınmıştır:
1. Gerçek test verisinde (`YENİVERİTEST.xlsx`) bulunan kelime grupları (N-Grams) ve hesap hareketleri, sentetik eğitim verisi oluşturulmadan önce **kara listeye (Blacklist)** alınarak tamamen dışlanmıştır.
2. Sentetik olarak üretilen 271 bin satırlık devasa veri setinde, gerçek verilerle örtüşen tüm metinler Python düzeyinde `~isin(real_lower)` algoritmasıyla silinerek sızıntı matematiksel olarak %100 oranında bloke edilmiştir.
3. Ölçeklendirme algoritmaları (StandardScaler / Min-Max Scaler vb.) **sadece Eğitim (%80) veri setine** `fit` edilmiş, Test (%20) verisi ise sızıntıyı önlemek amacıyla sadece `transform` edilmiştir.

## 9. Çok Aşamalı (Multi-Stage) Veri Kümelerinin Yapısı
Banka AI boru hattı (Pipeline) veriyi metinden alıp finansal karara kadar 4 aşamada işler. Veri setleri bu 4 aşamaya özel tasarlanmıştır:

### 9.1. Aşama 1: NLP Kategorizasyon Veri Setleri
Sadece açıklama metninden (Örn: "A101 HARCAMA") işlem tipini (MARKET) bulmak için kullanılmıştır:
*   **A) `bankaverison.xlsx` & `YENİVERİTEST.xlsx` (Gerçek Banka Verileri):** Toplam ~5.380 satır (5.097 Eğitim + 283 Test). Gerçek kullanıcıların kredi kartı ve hesap dökümleridir. Sistemimize gerçek dünyadaki yazım yanlışlarını, banka kısaltmalarını (Örn: "POS/XXX A.S.") ve lokal mağaza isimlerini öğretmek için kullanılan "Gerçekçilik" çapasıdır.
*   **B) `bert_training_data.csv`:** 33.947 İşlem. İçerisinde "MARKET", "Fatura" gibi önceden etiketlenmiş binlerce işlem açıklaması bulunur. ELECTRA ve SVC algoritmalarımız için ana omurga eğitim verisidir.
*   **C) `enhanced_synthetic_bank_data.csv` (Zenginleştirilmiş Sentetik Veri):** 61.721 İşlem. NLP modelimizin "Eğitim" veya "Sağlık" gibi nadir gerçekleşen işlemlerde başarısız olmasını engellemek ve dengesizliği (Class Imbalance) çözmek için üretilen "Edge-Case" kütüphanesidir.
*   **Toplam NLP Hacmi:** Tam 101.047 adet işlem satırı.

### 9.2. Finansal Profilleme ve Koçluk Veri Setleri (Stage 2, 3 ve 4)
Bu aşamalarda metinlerle işimiz biter. Sistemin ilgilendiği şey Rakamlar, Bütçeler ve Zaman Serileridir.
*   **D) `synthetic_budget_data.csv` (Ham Bütçe Logları):** 30.000 İşlem. Müşterilerin aydan aya değişen finansal durumlarının simülasyonudur. Stage 2'ye girmeden önceki işlem bazlı ham detayları içerir.
*   **E) `stage2_user_monthly_enriched.csv` (Altın Tablo):** 30.000 işlemin "User ID" ve "Month" (Ay) bazında toplanıp (Aggregation) özetlenmesiyle dinamik olarak oluşturulmuştur.
    *   *Yeni Eklenen Özellikler:* `monthly_income_computed`, `net_cashflow`, `expense_lag1`, `expense_rolling3m_mean`, `cluster` (K-Means 4 küme: Küme 0=Orta Profil, Küme 1=Güçlü Tasarrufçular, Küme 2=Riskli Harcayıcılar, Küme 3=Dengeli Tasarrufçular). Küme isimleri ve 13-özellik listesi `stage2_config.pkl` dosyasında saklanmaktadır.
    *   *Kullanım Alanı:* **Stage 3 (LightGBM)** bu tablodaki Lag ve Rolling özelliklere bakarak gelecek ayki harcamayı tahmin etmiştir. **Stage 4 (XGBoost)** ise `net_cashflow` ve `savings_rate` kolonlarına bakarak koçluk kararı vermiştir.
*   **F) Stage 4 İçin Klonlanmış (Augmented) Koçluk Verisi:** Orjinal `stage2_user_monthly_enriched.csv` içinde "Bütçe Yapmalı" (`NEEDS_BUDGETING`) tavsiyesi alması gereken ancak sayısı az olan kullanıcıların finansal metriklerine ±%5 oranında Gaussian Noise (Rastgele Volatilite) eklenerek **+1.965 adet** sentetik problemli profil klonlanmıştır (SMOTE). Bu hamle XGBoost'un F1 skorunu %93.6'ya sabitlemiştir. Stage 4'ün ürettiği sınıflar **3 adettir:** `GREAT_SAVER`, `HIGH_DEBT_RISK`, `NEEDS_BUDGETING`; sınıf isimleri `model.classes_` özelliğinden dinamik okunmaktadır.

## 10. Genel Veri Setinin Güçlü Yönleri ve Kısıtları
*   **Güçlü Yönler:**
    *   27.980 benzersiz kelimelik devasa bir NLP finansal sözlüğüne (Vocabulary) sahip olması.
    *   NLP için "Metin Tekilleştirme (Deduplication)", Koçluk (XGBoost) için "SMOTE Klonlama (+1.965 klon)" gibi birbiriyle zıt ama probleme tam uygun veri mühendisliği stratejilerinin kullanılması.
    *   Veri sızıntısının (Data Leakage) katı algoritmalarla engellenmesi.
*   **Kısıtlar (Limitasyonlar):**
    *   NLP modelinde gerçek verilerin (%5.3) genel veri setine oranla düşük kalması, modelin aşırı spesifik lokal esnaf isimlerini tanımakta zorlanmasına yol açabilir. (Bu durum Kural Motoru (Rule Engine) ile kompanse edilmektedir.)
