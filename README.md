# LIGHTWEIGHT-RAG PDF Soru-Cevap Uygulaması

Bu proje, PDF dosyaları yükleyerek bu dosyaların içeriği hakkında sorular sormanızı sağlayan, web tabanlı bir Retrieval-Augmented Generation (RAG) uygulamasıdır. Kullanıcı tarafından yüklenen PDF'in metin içeriği bir vektör veritabanına dönüştürülür ve sorulan sorular, bu veritabanından en ilgili metin parçaları bulunarak Google Gemini API'si aracılığıyla cevaplanır.

## Temel Özellikler

- **PDF Yükleme:** Kolayca PDF dosyaları yükleyip sisteme dahil etme.
- **Vektör Arama:** Yüklenen metinler üzerinde anlamsal arama yapmak için `FAISS` vektör veritabanı kullanımı.
- **Yapay Zeka Destekli Cevaplar:** Sorulara bağlama uygun ve doğru cevaplar üretmek için Google Gemini (`gemini-1.5-flash`) entegrasyonu.
- **Basit Web Arayüzü:** Dosya yükleme, soru sorma ve cevapları görüntüleme işlemleri için kullanıcı dostu bir arayüz.
- **Docker Desteği:** `docker-compose` ile projenin kolayca kurulup çalıştırılması.

---

## Teknik Akış: Nasıl Çalışır?

Uygulama, bir soruyu cevaplamak için üç ana adımdan oluşan bir RAG mimarisi kullanır:

#### 1. PDF Yükleme ve İşleme (`/upload`)
- Kullanıcı bir PDF dosyası yüklediğinde, Flask sunucusu dosyayı alır.
- `PyPDF2` kütüphanesi ile PDF'in metin içeriği çıkarılır.
- Metin, yönetilebilir daha küçük parçalara (`chunk`) bölünür.
- `sentence-transformers` modeli kullanılarak her bir metin parçası sayısal bir vektöre (embedding) dönüştürülür.

#### 2. Vektör Veritabanı
- Oluşturulan vektörler, hızlı ve verimli benzerlik araması sağlayan `FAISS` indeksine eklenir.
- Bu indeks (`index.faiss`) ve metin parçalarının kendisi (`meta.json`), `data/` klasöründe saklanarak kalıcılık sağlanır. Her yeni dosya yüklendiğinde bu veritabanı güncellenir.

#### 3. Soru Sorma ve Cevap Alma (`/ask`)
- Kullanıcı bir soru sorduğunda, soru metni de aynı `sentence-transformers` modeli ile bir vektöre dönüştürülür.
- FAISS veritabanında bu soru vektörüne en yakın (anlamsal olarak en benzer) metin parçaları bulunur.
- Bu metin parçaları, bir "bağlam" (context) olarak hazırlanır ve kullanıcının sorusuyla birlikte Google Gemini API'sine gönderilen bir prompt'a eklenir.
- Gemini, kendisine sunulan bu bağlamı kullanarak soruyu cevaplar ve sonuç kullanıcı arayüzünde gösterilir.

---

## Kurulum ve Çalıştırma

Projeyi yerel makinenizde çalıştırmak için aşağıdaki adımları izleyin.

#### Gerekli Araçlar
- [Docker](https://www.docker.com/get-started)
- [Docker Compose](https://docs.docker.com/compose/install/)

#### Adım Adım Kurulum

1.  **Projeyi Klonlayın:**
    ```bash
    git clone <proje_repository_adresi>
    cd <proje_dizini>
    ```

2.  **Ortam Değişkenlerini Ayarlayın:**
    - `.env.example` dosyasını kopyalayarak `.env` adında yeni bir dosya oluşturun.
      ```bash
      cp .env.example .env
      ```
    - `.env` dosyasını bir metin düzenleyici ile açın ve kendi Google Gemini API anahtarınızı girin. API anahtarını [Google AI Studio](https://aistudio.google.com/app/apikey)'dan alabilirsiniz.
      ```env
      USE_LOCAL_LLM=false
      GEMINI_API_KEY=BURAYA_API_ANAHTARINIZI_YAPISTIRIN
      CHUNK_SIZE=400
      ```

3.  **Uygulamayı Başlatın:**
    - Aşağıdaki komut ile Docker container'larını oluşturun ve başlatın. `--build` bayrağı, bağımlılıkların kurulmasını sağlar.
      ```bash
      docker-compose up --build
      ```
    - İlk başlatma, Docker imajının indirilmesi ve Python bağımlılıklarının kurulması nedeniyle biraz zaman alabilir.

4.  **Uygulamaya Erişin:**
    - Kurulum tamamlandıktan sonra, web tarayıcınızdan `http://localhost:8000` adresine giderek uygulamayı kullanmaya başlayabilirsiniz.

---

## Proje Yapısı

```
/
├── docker-compose.yml      # Uygulama servislerini tanımlar.
├── .env.example            # Ortam değişkenleri için şablon.
├── README.md               # Bu dosya.
├── app/
│   ├── Dockerfile          # Uygulamanın Docker imajını oluşturur.
│   ├── app.py              # Flask sunucusu ve RAG mantığı.
│   ├── requirements.txt    # Python bağımlılıkları.
│   └── static/
│       └── index.html      # Web arayüzü.
└── data/                   # Oluşturulan indeks ve meta verilerin saklandığı dizin.
    ├── index.faiss         # (Oluşturulur) FAISS vektör indeksi.
    └── meta.json           # (Oluşturulur) Metin parçaları ve kaynak bilgileri.
```


Sorular;
1. istanbul Bölge Adliye Mahkemesi 37. Hukuk Dairesi’nde görülen davada dosya neden Yargıtay 20. Hukuk Dairesi’ne gönderildi?
2. İstanbul Bölge Adliye Mahkemesi 13. Hukuk Dairesi kararına göre istinaf incelemesi için hangi daire görevli bulundu?
3. Fikri mülkiyet hakları davasında davacı Fikri ve Sınai Haklar Kanunu (FSEK) kapsamında hangi özel talebi ileri sürdü?
4. Vekalet ücretine ilişkin emsaller nelerdir - kararlar ekleyince gelmiyor