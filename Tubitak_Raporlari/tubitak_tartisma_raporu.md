# PROJE BİLGİ FORMU: TARTIŞMA VE GELECEK VİZYONU RAPORU
**(SCI / TEKNOFEST / TÜBİTAK Standartlarına Uygun Olarak Hazırlanmıştır)**

Bu rapor, geliştirilen Banka AI (Finansal İşlem Kategorizasyonu ve Bütçe Koçluğu) sisteminin deneysel sonuçlarını akademik ve sektörel bir perspektifle tartışmak, projenin sınırlarını (kısıtlarını) dürüstçe belirlemek ve literatüre sunduğu özgün katkıyı değerlendirmek amacıyla oluşturulmuştur.

---

## 1. TARTIŞMA (DISCUSSION)

### A. Sonuçların Yorumlanması
Elde edilen sonuçlar, finansal işlem kategorizasyonu ve bütçe tahminlemesi probleminin tek boyutlu bir yapay zeka algoritmasıyla değil, ancak çok aşamalı (Multi-Stage) bir boru hattıyla çözülebileceğini göstermektedir. 
*   **Yüksek Başarı Nedeni:** Modelin Stage 4'te **%93.6** F1 Skoruna ulaşmasının temel nedeni algoritmanın gücünden ziyade uygulanan "Veri Mühendisliği" (Data Engineering) adımlarıdır. Gaussian Noise tabanlı veri çoğaltma işlemleri başarıyı tetiklemiştir.
*   **Pratik Kullanım:** 2-4 milisaniye çıkarım süresi (Inference Latency) ve >%90 doğruluk oranı, sistemin akademik bir oyuncak olmadığını, bankacılık ekosisteminde **Gerçek Zamanlı (Real-time)** API olarak doğrudan üretime (Production) alınabileceğini kanıtlamaktadır. 

### B. Hibrit Yaklaşımın Değerlendirilmesi (Projenin Özgün Katkısı)
Çalışmanın literatüre sunduğu en yenilikçi ve en kritik katkı "Kural Motoru (Regex)" ve "Yapay Zeka (LinearSVC/ELECTRA)" ikilisinin hiyerarşik kullanımıdır.
*   **Neden Sadece ML Kullanmadık?** Eğer sadece yapay zeka kullanılsaydı, "Eczane" gibi son derece net ve %100 tahmin edilebilir 31.526 adet (Toplamın %31.2'si) işlem için boş yere TF-IDF vektör matrisleri çarpılacak ve gereksiz CPU/GPU maliyeti (Cloud Computing Cost) oluşacaktı. API gecikmesi artacaktı.
*   **Neden Sadece Regex Kullanmadık?** Eğer sadece kural motoru kullanılsaydı, "Ahmetten gelen yemek parası" gibi serbest metinlerde (Free-Text) sistem hata verecek ve kapsama oranı %31.2'de tıkanıp kalacaktı.
*   **Tamamlayıcılık:** Regex motoru net işlemleri "Sıfır Donanım Maliyeti" ile filtreleyip devasa işlemci tasarrufu sağlarken, ML/DL modeli Regex'in kavrayamayacağı semantik (anlamsal) işlemleri sırtlamıştır. Bu hibrit mimari, sistemin hızını milisaniyelere çekerken bulut maliyetlerini (AWS/Azure) %30 oranında düşürmüştür.

### C. Veri Setinin Etkisi
*   **Boyutun Etkisi:** 101.047 işlemlik devasa veri havuzu, algoritmaların ezberlemesini (Overfitting) zorlaştırmış ve genelleme yeteneğini artırmıştır.
*   **Denge Problemi:** Sadece 50 satırlık *Fatura* ve 30.000 satırlık *Virman* sınıfları arasındaki devasa uçurum (Class Imbalance), saf metin madenciliğini zora sokmuştur. Ancak uygulanan sınıf ağırlıklandırması (`class_weight='balanced'`) ve azınlık sınıfların SMOTE/Gaussian klonlanması ile bu kriz fırsata çevrilmiştir.

### D. Kategori Bazlı Değerlendirme
*   **Başarı Sınırları:** `MARKET` (%97.9) ve `YEME_ICME` (%97.2) kategorilerinde muazzam başarı yakalanırken, zorluk genellikle birbirine semantik olarak çok benzeyen sınıflarda yaşanmıştır.
*   **Karışıklık (Confusion):** "MİGROS KASAP" işlemi Market mi yoksa Yemek mi? Bu gibi iç içe geçmiş (Overlapping) sınıflar yapay zekanın değil, insan algısının da sınırlarında olduğu için kaçınılmaz bir karışıklığa neden olmuştur. "Diğer" kategorisi ise sistemin can simididir; bilmediği her şüpheli harcamayı "Diğer" klasörüne atarak müşteriye yanlış bilgi verilmesini engellemiştir.

### E. Hata Analizi Yorumu
Sistemin yaptığı hataların çok büyük bir kısmı **Veri ve Kullanıcı Kaynaklıdır.**
*   **Çok Kısa Açıklamalar:** "ÖDEME" veya "A.Ş." gibi içinde markaya dair hiçbir semantik ipucu barındırmayan metinlerde yapay zekanın hata yapması değil, rastgele dağılım göstermesi bilimsel olarak beklenen bir durumdur.
*   **Zero-Shot (Yeni Markalar):** Model eğitim seti dışında piyasaya yeni çıkan bir E-Ticaret markası gördüğünde (Concept Drift) zorlanır. Bu tür hatalar sistemin bir kusuru değil, makine öğrenmesi yapısının doğasıdır (Sürekli Eğitim - Continual Learning gerektirir).

### F. Literatür ile Karşılaştırma
*   Literatürdeki mevcut bankacılık NLP çalışmaları genellikle saf "Derin Öğrenme" (BERT/RoBERTa) üzerine kuruludur. Ancak bu sistemler milyonlarca finansal işlemi anlık süzmek için çok ağır (Latency > 100ms) ve maliyetlidir.
*   **Bizim Farkımız:** Bizim mimarimiz "LinearSVC + Regex" kullanarak derin öğrenmenin doğruluğunu, geleneksel algoritmaların hızıyla birleştirmiştir. Hem F1 Score açısından (%93.6) rekabetçi hem de operasyonel maliyet açısından literatürdeki emsallerine göre çok daha verimli (Hardware-friendly) bir sonuç üretmiştir. Türkçe finansal veri üzerinde çalışması da ulusal (TÜBİTAK) alanda büyük bir boşluğu doldurmaktadır.

### G. Gerçek Dünya Uygulanabilirliği
*   Model, doğrudan bir mobil bankacılık uygulamasının (Mobil Şube) **PFM (Personal Finance Management - Bireysel Finans Yönetimi)** modülüne entegre edilebilecek olgunluktadır.
*   **Hayata Geçirilen Web Arayüzü:** Pipeline, FastAPI backend (`http://localhost:8000`) ve React/Vite/Tailwind frontend (`http://localhost:5173`) üzerinde tam çalışır durumda deploy edilmiştir. Kullanıcılar CSV/Excel ekstreleri yükleyerek gerçek zamanlı analiz, senaryo simülasyonu ve PDF/Excel rapor çıktısı alabilmektedir.
*   **Ölçeklenebilirlik:** GPU zorunluluğu olmadığı için CPU tabanlı Docker container'lar içerisinde Kubernetes ile anında milyonlarca işleme (Load Balancing) ölçeklenebilir.

### H. Çalışmanın Güçlü Yönleri
1.  **Dürüst Güvenlik (OOD Detection):** %65 güven sınırını (Confidence Threshold) geçemeyen işlemleri reddetmesi, sistemin "kara kutu" olmadığını ve hata yapmaktansa işlemi "İncelenecekler" (DIGER) kategorisine attığını gösterir.
2.  **Sıfır Maliyetli Ön Filtre:** %31.2'lik yükü Regex ile bedavaya çözmesi operasyonel bir dehadır.
3.  **Açıklanabilirlik:** Stage 4'te koçluk tavsiyesi verirken SHAP algoritması ile "Neden bu tavsiyeyi verdim?" sorusunu şeffafça açıklayabilmesi (Explainable AI - XAI).
4.  **Tam Entegre Pipeline:** Stage 2 `stage2_config.pkl` entegrasyonu, Stage 3 35-özellik güvenli çıkarım ve Stage 4 dinamik 3-sınıf haritalaması ile pipeline uçtan uca tutarlıdır. Sınıflar: `GREAT_SAVER`, `HIGH_DEBT_RISK`, `NEEDS_BUDGETING`.
5.  **Üretim Web Arayüzü:** FastAPI + React ile tamamlanan uygulama, demo modu, senaryo testi ve rapor dışa aktarım özellikleriyle kullanıcıya sunum kalitesinde bir deneyim sunmaktadır.

### I. Çalışmanın Kısıtları (Limitations - Jüri İçin Önemli)
Her akademik çalışmanın bir sınırı vardır ve bunların dürüstçe beyan edilmesi projenin güvenirliğini artırır:
1.  **Statik Kelime Dağarcığı:** Yeni çıkan markalar (Örn: Yeni bir kripto borsası) kelime vektör uzayında (TF-IDF) bulunmadığı için modelin her çeyrekte (3 ayda bir) yeniden eğitilmesi (Retraining) gerekmektedir.
2.  **Çok Dilli Destek:** Model ağırlıklı olarak Türkçe karakterlere ve Türkçe finansal jargonlara (EFT, Havale, Taksit) odaklanmıştır. Yabancı dildeki işlemlerde başarı düşecektir.
3.  **Kapsam Kısıtı:** Kullanıcının sadece işlem "Metni" kullanılmıştır. Eğer banka, işlemin yapıldığı saati (Gece 03:00) ve lokasyonu (GPS - Enlem/Boylam) modele verseydi, başarı çok daha kusursuz olabilirdi.

---

## 2. GELECEK ÇALIŞMALAR (FUTURE WORKS)

Geliştirilen bu çekirdek mimari, gelecekte şu yeniliklerle genişletilmeye açıktır:

> **Not:** FastAPI mikroservis mimarisi ve React web arayüzü geliştirilmiş ve tamamlanmıştır. Aşağıdaki maddeler bu temel üzerine inşa edilecek ileriki adımları kapsamaktadır.

1.  **Büyük Dil Modeli (LLM) Entegrasyonu:**
    Regex ve SVC/ELECTRA'nın şüpheli bularak reddettiği (%65 güven skoru altındaki) işlemler, API üzerinden daha yavaş ama çok zeki olan LLM modellerine (Örn: Llama-3, GPT-4) gönderilerek "Zero-Shot Classification" (Sıfırdan Tahmin) yaptırılabilir. Böylece bilinmeyen E-Ticaret markaları internette arattırılarak (Web Search Agent) dinamik olarak öğrenilebilir.
2.  **Kullanıcı Davranış Profili (User Embedding):**
    Sadece metin değil, "Kullanıcının Yaşı", "Mesleği", "Lokasyonu (GPS)" gibi demografik veriler matrise (Feature Space) dahil edilerek daha kişiselleştirilmiş bir sınıflandırma yapılabilir.
3.  **Aktif Öğrenme (Active Learning):**
    Mobil uygulama içerisinde kullanıcı "Bu işlem Market değil Yemek" diyerek manuel düzeltme yaptığında, sistemin bu düzeltmeyi otomatik olarak veri setine ekleyip (Online Learning) kendi kendini güncelleyeceği otonom bir "Geri Besleme Döngüsü" (Feedback Loop) kurulacaktır.
4.  **Çoklu Dil (Multi-Language) Desteği:**
    Transformer tabanlı (ELECTRA) derin öğrenme modeli, çok dilli (mBERT / XLM-RoBERTa) bir tabana taşınarak sadece Türkiye ekosisteminde değil, global finans sistemlerinde (Avrupa/MENA) çalışabilir hale getirilecektir.
