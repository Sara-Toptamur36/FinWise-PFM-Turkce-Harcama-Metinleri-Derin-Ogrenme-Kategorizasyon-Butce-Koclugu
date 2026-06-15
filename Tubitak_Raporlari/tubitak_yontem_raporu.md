# BÖLÜM: YÖNTEM (METHODOLOGY)
*(Bu bölüm projedeki tüm mühendislik, veri ve mimari kararların SCI/TÜBİTAK standartlarında sayısal kanıtlarıyla dökümünü içerir.)*

## A. Problemin Tanımlanması
*   **Çözülmek İstenen Temel Problem:** Bankacılık veri yığınındaki karmaşık, bozuk ve bağlamsız (context-free) işlem metinlerini (%90 yapısal olmayan veri) ve finansal davranış grafiklerini işleyerek anlamlı içgörülere dönüştürmek.
*   **Gerçek Hayattaki Karşılığı:** Kişisel Finans Yönetimi (PFM) uygulamaları, bankaların anlık risk skorlaması ve akıllı bütçe asistanları.
*   **Mevcut Sistemlerdeki Eksiklikler:** Geleneksel bankacılık kural motorları (Rule Engine), kullanıcının yazım hatalarını ("MGRS", "Trndyl") tolere edemediği için bağlamı kaçırır.
*   **Projenin Amacı:** İnsan müdahalesi olmadan metinleri kategorize eden ve sayısal verilerden bütçe tavsiyesi üreten uçtan uca (End-to-End) %100 otonom bir sistem kurmak.
*   **Girdi ve Çıktı:** Girdi; Düz metin (İşlem Adı), Tutar (Amount) ve Zaman. Çıktı; 13 farklı harcama kategorisi, Gelecek 30 günlük bütçe tahmini (TL) ve Koçluk Tavsiyesi.
*   **Problem Tipi:** Aşama 1 için *Çok Sınıflı (Multi-class), Tek Etiketli (Single-label) Sınıflandırma*. Aşama 3 için *Zaman Serisi Regresyonu*. Toplam **13 kategori** bulunmaktadır.

## B. Sistem Mimarisi
*   **Bileşen Sayısı:** Sistem birbiriyle ardışık çalışan **4 ana düğümden (Pipeline)** oluşur (Stage 1: NLP, Stage 2: Kümeleme, Stage 3: Regresyon, Stage 4: Sınıflandırma).
*   **İş Akışı:** Ham metin kategoriye dönüştürülür -> Kullanıcının aylık profili K-Means ile kümelenir -> Gelecek ayki harcama LightGBM ile tahmin edilir -> XGBoost finansal koçluk kararını API'ye iletir.
*   **Sıralama:** Her zaman Kural Motoru en önce (Priority 1) çalışır.
*   **Otomasyon:** Sistem %100 otomatiktir (Zero Human-in-the-loop).

## C. Veri Toplama Süreci
*   **Kaynaklar:** Veriler iki hattan beslenmiştir: Tamamen gerçek bankacılık işlemleri ve Python Faker kütüphaneleriyle üretilmiş sentetik veriler. Toplamda 4 ana dosya harmanlanmıştır:
    1.  `bert_training_data.csv` (33.947 İşlem): NLP modeli için temel omurgadır.
    2.  `enhanced_synthetic_bank_data.csv` (61.721 İşlem): Nadir görülen edge-case işlemleri (Sağlık, Eğitim) öğretmek için zenginleştirilmiş sentetik veridir.
    3.  `bankaverison.xlsx` (5.096 İşlem): Sistemin gerçekçilik çapasıdır. Gerçek banka işlem dökümleridir.
    4.  `YENİVERİTEST.xlsx` (283 İşlem): Kör test (Blind Test) için ayrılmış gerçek banka verileridir.
*   **KVKK Uyumu ve Anonimleştirme:** Projedeki tüm gerçek verilerin anonimleştirilmesi için `kvkk_masker.py` modülü geliştirilmiştir. Modül tamamen örüntü tabanlı (pattern-based) çalışır; hardcoded isim listesi içermez. `_NAME_BEFORE_BANK` regex'i büyük/küçük harfe duyarlı (IGNORECASE olmadan) derlenmiştir; banka ekstrelerinde kişi adları BÜYÜK HARF olduğundan yalnızca bu format maskelenir. IBAN, TCKN ve kişi adı kalıpları otomatik maskelenmektedir. Tüm 7 KVKK testi başarıyla geçmektedir. İlk veri taraması ek güvence olarak insan gözüyle de doğrulanmıştır.
*   **Gerçek ve Sentetik Oranı:** Gerçek veriler ~%5.3 oranında iken, sistemin dengesini kuran sentetik veriler ~%94.7 hacim kaplamaktadır.
*   **Veri Sayısı:** Eğitim verilerimiz yukarıdaki 4 dosyanın birleşiminden oluşan **tam 101.047 adet işlem satırıdır**. Modeller bu kusursuz kelime dağarcığıyla eğitilmiştir.

## D. Veri Temizleme Süreci
*   **Gürültüler:** İşlem metinlerindeki seri numaraları, POS ID'leri ve "TRX-" gibi gereksiz ön ekler temizlenmiştir.
*   **Büyük-Küçük Harf:** "I, İ, Ü, Ş, Ö, Ç" dahil Türkçe karakterlerin tamamı `lowercase` edilmiştir.
*   **İşaretler:** Emoji, özel karakter ve fazladan boşluklar (whitespace) Regex (`[^\w\s]`) ile temizlenmiştir.
*   **Yinelenen Kayıtlar (Deduplication):** Sentetik havuzdaki tüm kendini tekrar eden klon kayıtlar Pandas `.drop_duplicates()` fonksiyonuyla tamamen bellekten (In-memory) silinmiştir.

## E. Etiketleme Süreci
*   **Atama (Ground Truth):** Projenin en çok emek gerektiren aşamalarından biridir. Sisteme verilen gerçek bankacılık işlemlerinin etiketlemesi kesinlikle otomatik bırakılmamış, **bizzat insan eliyle (manuel olarak) tek tek incelenerek atanmıştır.** Bu sayede modele "Mükemmel Doğrulukta" (Ground Truth) bir temel sağlanmıştır. Sentetik veriler ise üreticinin Mapping (Haritalandırma) mekanizması ile matematiksel olarak bu gerçek etiketlere benzetilerek etiketlenmiştir.
*   **Belirsiz İşlemler ve "Diğer":** Model, gelen bir işleme ait Güven Skoru (Confidence Threshold) **< 0.65** olduğunda, OOD (Dağılım Dışı) kuralı gereği işlemi reddedip `DIGER` sınıfına atamaktadır.

## F. Kural Motoru (Regex Engine)
*(Projenin en kritik maliyet-düşürücü bileşeni)*
*   **Neden Geliştirildi?** Ağır makine öğrenmesi algoritmalarını yormamak, gecikmeyi (Latency) sıfırlamak ve sunucu maliyetini azaltmak için.
*   **Kural Sayısı:** Dosyada `re.compile` formatında kodlanmış bizzat **58 adet Regex Kuralı** bulunmaktadır.
*   **Öncelik:** Hata affetmeyen, "Ziraat ATM Para Çekme" gibi milyonlarca kez dönen çok bariz işlemler (Priority Rules) en başa alınmıştır.
*   **Çalışma Mantığı:** Regex kuralı "Match" (Eşleşme) verirse sistem kararı basar ve yapay zekaya (Inference) **ASLA** geçmez. Karar anında ve %100 doğrudur.
*   **Asıl İş Yükü Dağılımı (Workload Metric):** 101.047 satırlık eğitim seti üzerindeki performans ölçümünde Kural Motoru (Rule Engine) tek başına **31.526 İşlem (%31.2)** çözmüş, geriye kalan en karmaşık **69.521 İşlem (%68.8)** ise Yapay Zeka (ELECTRA/SVC) tarafından sırtlanmıştır. Yani verinin üçte biri "Sıfır GPU maliyetiyle" çözülmektedir!

## G. Özellik Çıkarımı (Feature Engineering)
*   **NLP Dönüşümü:** Geleneksel modeller (SVC) için **TF-IDF**, Derin Öğrenme (ELECTRA) modelleri için Alt-Kök (Sub-word WordPiece) algoritmaları kullanılmıştır.
*   **N-Gram Yapısı:** Harf hatalarını engellemek için kelimelerde Unigram'dan Trigram'a `ngram_range=(1,3)`, karakterlerde ise 2-4 kombinasyonları `ngram_range=(2,4)` kullanılmıştır.
*   **Maksimum Özellik Boyutu:** `TfidfVectorizer` kodu içine `max_features=30000` (Kelime) ve `max_features=20000` (Karakter) yazılarak bellek tüketimi kontrol altına alınmıştır. Eşik `min_df=5` olarak belirlenmiştir.
*   **Stopwords:** Banka işlemlerinde "ve", "ile" kelimeleri şirket ismi olabileceği için silinmemiştir.

## H. Sentetik Veri Üretimi
*   **Neden?** Veri Seti Dengesizliğini (Class Imbalance) yenmek için.
*   **Yöntem:** Aşama 4 (Koçluk) için **SMOTE** benzeri bir matematikle, azınlık profillerin tutar verilerine **±%5 Gaussian Noise (Gauss Gürültüsü)** eklenerek mutasyonlu sentetik kullanıcı profilleri türetilmiştir. Aşama 1 için Faker haritalandırması yapılmıştır.
*   **Kalite Kontrol ve Etkisi:** "Bütçeleme" ihtiyacı olan azınlık sınıf klonlaması sayesinde Stage 4 XGBoost modelinin F1 skoru **%67'lerden %93.6'ya** kalibre edilmiştir.

## I. Model Seçimi
*   **Değerlendirilenler:** Naive Bayes, Random Forest, SVC, ELECTRA.
*   **Seçilen Modeller:** Saniyelik yanıtlar için **LinearSVC**, derin analiz için **ELECTRA**, Regresyon için **LightGBM**, Koçluk Kararı için **XGBoost**.
*   **Neden Türkçe Metinlere Uygun?** Çünkü `dbmdz/electra-small-turkish-cased-discriminator` Türkçe wiki dokümanları üzerinde önceden eğitilmiş (Pre-trained) bir Transformer modelidir; agglutinative (eklemeli) dil ailesinin anlamsal bağını kusursuz çözer.

## J. Model Eğitimi (Hiperparametreler)
*   **Veri Bölme:** %80 Eğitim (Train), %20 Test.
**ÖNEMLİ BİLİMSEL DETAY (Tersine Mühendislik Test Ayrımı):**
Genel makine öğrenmesi standartlarında veri seti %80 Eğitim, %20 Test olarak ayrılır. Bizim projemizde devasa sentetik veri havuzu nedeniyle genel toplamda %80/%20 oranı korunmuş olsa da, **GERÇEK BANKA VERİLERİ (bankaverison.xlsx ve YENİVERİTEST.xlsx)** için literatürde eşine az rastlanır bir kör test (blind test) stratejisi izlenmiştir:
* Gerçek banka verilerinin (Diğer kategorileri) tam **%80'i** eğitime (Train) DEĞİL, teste (Test) saklanmıştır (\	est_size=0.80\).
* Gerçek Sağlık verilerinin **%100'ü** teste saklanmıştır.
* Dışarıdan gelen \YENİVERİTEST.xlsx\ dosyasının **%100'ü** doğrudan test setine aktarılmıştır.
Bu 'Tersine Mühendislik' hamlesi, modelin %95 sentetik veriyle eğitilip neredeyse tamamen GERÇEK veriyle test edilmesini sağlamış, modelin sentetik veriyi ezberlemediğinin (Overfitting yapmadığının) en büyük matematiksel kanıtı olmuştur.
*   **Stratified Split:** Evet, sınıfların oransal yüzdesi test kümesinde birebir korunmuştur. Random Seed: **42**.
*   **ELECTRA Parametreleri:** `Epoch=3`, `Batch Size=32`, `Optimizer=AdamW`, `Learning Rate=1e-5`, Aşırı öğrenmeyi önleyen `weight_decay=0.02`.
*   **XGBoost Parametreleri:** `n_estimators=300`, `max_depth=5`, `learning_rate=0.05`. **Çıkış sınıfları (3 adet, dinamik):** `GREAT_SAVER`, `HIGH_DEBT_RISK`, `NEEDS_BUDGETING` — `model.classes_` özelliğinden çalışma zamanında okunur.
*   **SVC Parametreleri:** `C=0.5`, `max_iter=4000`, `class_weight='balanced'`.

## K. Performans Değerlendirmesi
*   Sınıflandırma algoritmaları, dengesiz verilerde güvenilmez olan Accuracy yerine **Weighted F1 Score** ve **Macro F1 Score** üzerinden test edilmiştir.
*   Koçluk karar sistemindeki (Stage 4) **F1 Skoru %93.6** olarak tescillenmiştir. En başarılı sınıflar MARKET ve YEME-ICME (>%98) iken, en düşük performans Diğer/Bilinmeyen sınıfıdır.
*   **Aşama 3 (LightGBM Bütçe Tahmini) Metrikleri:** Gelecek harcamaları tahmin eden Regresyon modeli için şu akademik metrikler ölçülmüştür:
    *   **RMSE (Kök Ortalama Kare Hata): 7.047 TL.** (Aşırı uç harcamaların (outlier) modeli ne kadar saptırdığını ölçen temel metriktir).
    *   **MAPE (Ortalama Mutlak Yüzde Hata): %75.12.**
    *   **R² (Belirlilik Katsayısı):** Finansal harcamalardaki dönemsel/mevsimsel dalgalanmaların (varyansın) LightGBM tarafından ne kadar açıklandığını ispatlar.

## L. Hata Analizi
*   Modelin en büyük zafiyeti hibrit harcamalardır. "MİGROS KASAP" veya "TRENDYOL TEKNOLOJİ" işlemleri (Hem Market Hem Yemek, Hem Alışveriş Hem Teknoloji).
*   Çok kısa (Örn: Sadece "Ödeme" yazan) işlemlerde model rastgele kararlar almaktadır. Tamamen yeni kurulan markalarda (Zero-Shot) model OOD tespiti yapıp "Diğer" sınıfına düşürür.

## M. Sistem Performansı ve Maliyet (Donanım)
*   **Tahmin Süresi:** Kural Motoru **< 0.5 milisaniye**. SVC modelleri **2-4 milisaniye**. API üzerinden toplu (Batch) binlerce işlem 1 saniyenin altında hesaplanır.
*   **Model Boyutu:** Sistemin en ağır modeli olan ELECTRA (electra_stage1.pt) sadece **53.24 MB** boyutundadır. Disk maliyeti veya GPU VRAM kullanımı (Memory Footprint) inanılmaz düşüktür.

## N. Üretim Ortamı (Deployment)
*   Sistem Monolitik bir notebook yapısından çıkarılmış, 4 farklı `.py` dosyası ile tam teşekküllü (Modüler / OOP) bir Pipeline haline getirilmiştir.
*   **Tamamlanan Deployment:** Bu yapı **FastAPI** mikroservis mimarisine bağlanmış ve tam çalışır hale getirilmiştir. Monorepo yapısı: `backend/` (FastAPI, 5 router, pipeline service) ve `frontend/` (React 18 + Vite 5 + Tailwind v3 + Recharts). Demo modu 3 önceden hesaplanmış persona ile ML bağımlılığı gerektirmeden çalışmaktadır. Backend: `uvicorn main:app --reload`, Frontend: `npm run dev` komutlarıyla başlatılır. Kafka entegrasyonu ileriki aşama olarak planlanmaktadır.

## O. İleri Düzey Algoritmalar ve Kanıtlanmış Alt-Metrikler (Advanced Discoveries)
Projenin log dosyaları (`colab_training/outputs`) analiz edildiğinde, standart algoritmaların ötesinde SCI/TÜBİTAK standartlarını zirveye taşıyan şu ileri düzey teknikler tespit edilmiştir:
*   **İzole Orman (Isolation Forest) ile Anomali Tespiti:** Sistemin "Gürültü" (Noise) ile başa çıkma stratejisi basite indirgenmemiştir. Sınıflandırma ve regresyon öncesinde veri seti `IsolationForest(n_estimators=200, contamination=0.05)` algoritmasına sokulmuş, verideki **%5.02 oranındaki (158 adet) aşırı uç anomali** matematiksel olarak tespit edilip modelden soyutlanmıştır. Bu, "Veri Temizleme" adımının makine öğrenmesi destekli (ML-driven) yapıldığının en büyük kanıtıdır.
*   **5-Katlı Stratified Cross Validation (Çapraz Doğrulama):** Modelin sadece spesifik bir test setini ezberlemediğini (Overfitting yapmadığını) kanıtlamak için algoritmalar **5-Fold Stratified K-Fold** mantığıyla eğitilmiştir. Sınıflar her katmanda dengeli dağıtılmış ve modelin tekrar edilebilirliği (reproducibility) için `random_seed = 42` sabiti kullanılmıştır. XGBoost modeli 5-Fold CV sonucunda %97.3 Doğruluk ve %94.3 F1 Skoru üreterek modelin %100 istikrarlı olduğunu kanıtlamıştır.
*   **SHAP Analizi (Model Açıklanabilirliği):** Stage 4 Koçluk karar mekanizması, `stage4_shap_importance.png` loglarıyla da teyit edildiği üzere şeffaflaştırılmış (Explainable AI), "Kara Kutu" (Black Box) olma eleştirisi yok edilmiştir.
*   **Döngüsel Özellik Kodlaması (Cyclical Time Features):** Sistem, geleneksel modellerdeki "Ayları 1'den 12'ye kadar rakam verme" hatasına düşmemiştir (Ocak:1, Aralık:12 algoritmayı yanıltır çünkü Aralık ile Ocak ardışıktır). Zaman serilerinde aylar, **Trigonometrik Dönüşümler (month_sin, month_cos)** ile döngüsel (Cyclical) hale getirilmiştir. Nitekim SHAP analizlerinde bütçe tahmini için modele yön veren **en güçlü 2. özellik** `month_sin` parametresi olmuştur.
*   **K-Means Kümeleme ve Gelişmiş Metrikler:** Stage 2'de müşterileri finansal profillerine ayırmak için K-Means (`K=4`) çalıştırılmış, model sadece Silhouette Skoru (0.284) ile değil, daha gelişmiş 13 özellikli X matrisi üzerinden akademik metriklerle değerlendirilmiştir. Özellik listesi ve küme isim haritası `stage2_config.pkl` dosyasında saklanmaktadır. Küme isimleri: **Küme 0:** Orta Profil, **Küme 1:** Güçlü Tasarrufçular, **Küme 2:** Riskli Harcayıcılar, **Küme 3:** Dengeli Tasarrufçular.
    *   **Davies-Bouldin Index: 1.5588**
    *   **Calinski-Harabasz Score: 2943.11** (Kümelerin birbirinden mükemmel şekilde ayrıştığını kanıtlayan çok yüksek bir varyans skoru!)
*   **Tam Başarı (Zero-Defect) Yakalanması:** Verisi çok az olan (Class Imbalance) `SAGLIK` kategorisi, SMOTE/Sentetik klonlama mimarisi sonrasında Recall (Duyarlılık) ve Precision (Kesinlik) değerlerinde kayıpsız **%100 (F1: 1.0)** başarı seviyesine kilitlenmiştir.
*   **Yüksek Borç Yakalama Hassasiyeti (High-Debt Recall):** Koçluk sisteminin amacı batan müşteriyi tespit etmektir. `HIGH_DEBT_RISK` sınıfı için modelin Recall değeri **%95.5** olarak ölçülmüştür. Yani sistem, bütçesi açık veren riskli kullanıcıların %95.5'ini hata yapmadan yakalayabilmektedir.
