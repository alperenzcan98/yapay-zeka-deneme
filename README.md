# Sentetik E-posta RAG Sistemi

Türkçe şirket içi e-postalar üretir, ChromaDB'ye kaydeder ve Gemini 2.5 Flash ile sorulara cevap verir.

**Akış:** `generate` → `index` → `ask`

---

## Kurulum

**1. Kısa yolda sanal ortam oluştur** *(Windows MAX_PATH hatası için gerekli)*

```powershell
python -m venv C:\pv\yd
C:\pv\yd\Scripts\Activate.ps1
```

**2. Bağımlılıkları yükle**

```powershell
pip install -r requirements.txt
```

**3. API anahtarını ayarla**

```powershell
copy example.env .env
```

`.env` dosyasını açıp anahtarı girin → https://aistudio.google.com/app/apikey

```
GEMINI_API_KEY=buraya_gercek_anahtarinizi_yazin
```

---

## Kullanım

```powershell
# Venv'i aktif et
C:\pv\yd\Scripts\Activate.ps1

# 1. Sentetik e-posta üret
python -m yapay_zeka_deneme generate --samples 1500

# 2. ChromaDB'ye yükle (ilk seferinde embedding modeli indirilir ~420 MB)
python -m yapay_zeka_deneme index

# 3. Soru sor
python -m yapay_zeka_deneme ask "Bütçe revizyonu ile ilgili ne konuşuldu?"
```
