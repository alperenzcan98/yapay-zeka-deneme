"""Sentetik şirket içi e-posta üretimi.

Her thread içindeki e-postalar ayrı birer dict olarak döndürülür;
böylece her mail kendi metadata'sıyla ChromaDB'ye eksiksiz kaydedilebilir.
"""

from __future__ import annotations

import json
import random
import uuid
from pathlib import Path
from typing import List, Tuple

from .config import DATA_DIR, RAW_EMAILS


# ---------------------------------------------------------------------------
# Sabit listeler
# ---------------------------------------------------------------------------

FIRST_NAMES = (
    "Ayşe", "Mehmet", "Zeynep", "Can", "Elif", "Burak", "Selin", "Emre",
    "Deniz", "Kerem", "Ceren", "Onur", "Gizem", "Barış", "Pınar",
)
LAST_NAMES = (
    "Yılmaz", "Kaya", "Demir", "Çelik", "Şahin", "Yıldız", "Öztürk", "Arslan",
    "Doğan", "Kılıç", "Aslan", "Polat", "Koç", "Aydın",
)
DEPTS = ("İK", "Finans", "Yazılım", "Ürün", "Satış", "Operasyon", "Hukuk", "IT")
LOCS = ("İstanbul", "Ankara", "İzmir", "Bursa", "Remote")

SUBJECTS = [
    "Toplantı saati güncellemesi",
    "Bütçe revizyonu — onay",
    "VPN erişim talebi",
    "Yıllık izin onayı",
    "Sprint planlama notları",
    "Müşteri sözleşmesi taslağı",
    "Sunucu bakım penceresi",
    "Yeni işe alım süreci",
    "SLA ihlali bildirimi",
    "Proje kickoff materyalleri",
]

# Gövde şablonları; {saat} ile doldurulur
BODY_TEMPLATES = [
    "Merhaba {alici_ad}, toplantıyı yarın saat {saat} olarak öne çekiyoruz. Katılım linki aynı.",
    "{alici_ad}, ekteki Excel'deki kalemleri hafta sonuna kadar kontrol eder misiniz?",
    "Merhaba {alici_ad}, VPN profilini IT portalından yeniden indirmeniz gerekiyor; ticket açtım.",
    "{alici_ad}, izin talebiniz sistemde onaylandı; takvimde blok oluşturuldu.",
    "Merhaba {alici_ad}, backlog önceliklerini P0/P1 olarak işaretledim; review'da konuşalım.",
    "{alici_ad}, sözleşmenin 4. maddesindeki ceza koşullarını hukuk ile hizaladık.",
    "Merhaba ekip, pazar gecesi 02:00–04:00 arası üretim ortamında kısa kesinti olacak.",
    "{alici_ad}, yeni aday için teknik mülakatı Çarşamba öğleden sonra planlıyoruz.",
    "Merhaba {alici_ad}, dünkü kesinti için kök neden analizi ekte; aksiyon maddeleri atandı.",
    "{alici_ad}, lütfen bu hafta sonuna kadar geri bildirimlerini ilet.",
]

# Günler, aylar ve saatler için yardımcı listeler
DAYS = list(range(1, 29))
MONTHS = list(range(1, 13))
HOURS = list(range(8, 19))
MINUTES = ["00", "15", "30", "45"]


# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------

def _ascii_slug(name: str, surname: str) -> str:
    """Türkçe karakterleri ASCII'ye dönüştürerek e-posta yerel kısmı üretir."""
    s = (name + surname).lower()
    replacements = {
        "ı": "i", "İ": "i", "ğ": "g", "Ğ": "g",
        "ü": "u", "Ü": "u", "ş": "s", "Ş": "s",
        "ö": "o", "Ö": "o", "ç": "c", "Ç": "c",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    slug = "".join(c for c in s if c.isalnum())
    return (slug or "kullanici")[:14]


def _make_email(name: str, surname: str) -> str:
    """Kişi için şirket içi e-posta adresi üretir."""
    return f"{_ascii_slug(name, surname)}@sirket.local"


def _make_timestamp(rng: random.Random) -> str:
    """Rastgele bir tarih-saat dizesi üretir (GG.AA.YYYY SS:DD formatında)."""
    day = rng.choice(DAYS)
    month = rng.choice(MONTHS)
    hour = rng.choice(HOURS)
    minute = rng.choice(MINUTES)
    return f"{day:02d}.{month:02d}.2025 {hour:02d}:{minute}"


# ---------------------------------------------------------------------------
# Thread (mail zinciri) üretimi
# ---------------------------------------------------------------------------

def build_thread(depth: int, rng: random.Random) -> List[dict]:
    """Bir e-posta zinciri üretir ve her maili ayrı dict olarak döndürür.

    Args:
        depth: Zincirdeki mail sayısı (1–4 arası).
        rng: Deterministik rastgelelik için Random nesnesi.

    Returns:
        Kronolojik sıraya göre mail dict listesi. Her dict şu alanları içerir:
        mail_id, thread_id, sender_name, sender_email, receiver_name,
        receiver_email, subject, body, timestamp, position_in_thread.
    """
    thread_id = f"thr-{rng.randint(100_000, 999_999)}"
    subject = rng.choice(SUBJECTS)
    saat = f"{rng.randint(9, 17):02d}:{rng.choice(MINUTES)}"

    # Zincirdeki katılımcıları üret
    participants: List[Tuple[str, str, str]] = []  # (ad, soyad, dept)
    for _ in range(depth):
        ad = rng.choice(FIRST_NAMES)
        soyad = rng.choice(LAST_NAMES)
        dept = rng.choice(DEPTS)
        participants.append((ad, soyad, dept))

    emails: List[dict] = []
    base_ts = _make_timestamp(rng)

    for i in range(depth):
        sender_ad, sender_soyad, sender_dept = participants[i]

        # Alıcı: sonraki katılımcı; son mail'de tüm ekibe gönderilir
        if i + 1 < depth:
            recv_ad, recv_soyad, _ = participants[i + 1]
            receiver_name = f"{recv_ad} {recv_soyad}"
            receiver_email = _make_email(recv_ad, recv_soyad)
        else:
            receiver_name = "Ekip"
            receiver_email = "ekip@sirket.local"

        body = (
            rng.choice(BODY_TEMPLATES)
            .format(alici_ad=receiver_name.split()[0], saat=saat)
        )

        mail_id = f"{thread_id}_mail_{i}"

        emails.append({
            "mail_id": mail_id,
            "thread_id": thread_id,
            "sender_name": f"{sender_ad} {sender_soyad}",
            "sender_email": _make_email(sender_ad, sender_soyad),
            "receiver_name": receiver_name,
            "receiver_email": receiver_email,
            "subject": subject,
            "body": body,
            "timestamp": base_ts,
            "position_in_thread": i,
            # Ek bağlam için gönderen departmanı
            "sender_dept": sender_dept,
        })

    return emails


# ---------------------------------------------------------------------------
# Veri seti üretimi ve kayıt
# ---------------------------------------------------------------------------

def generate_dataset(n_samples: int, seed: int = 42) -> List[dict]:
    """n_samples kadar thread üretir; tüm mailleri düz liste olarak döndürür.

    Args:
        n_samples: Kaç thread üretileceği (her thread 1–4 mail içerir).
        seed: Tekrarlanabilirlik için rastgele tohum.

    Returns:
        Tüm threadlerden flat mail listesi.
    """
    rng = random.Random(seed)
    all_emails: List[dict] = []
    for _ in range(n_samples):
        depth = rng.randint(1, 4)
        thread_emails = build_thread(depth, rng)
        all_emails.extend(thread_emails)
    return all_emails


def save_emails(path: Path, emails: List[dict]) -> None:
    """Mail listesini JSONL formatında diske kaydeder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for mail in emails:
            f.write(json.dumps(mail, ensure_ascii=False) + "\n")


def load_emails(path: Path) -> List[dict]:
    """JSONL dosyasından mail listesini okur."""
    emails: List[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                emails.append(json.loads(line))
    return emails


def main_generate(n_samples: int = 1500, seed: int = 42) -> None:
    """CLI giriş noktası: e-postaları üretip diske kaydeder."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    emails = generate_dataset(n_samples, seed)
    save_emails(RAW_EMAILS, emails)
    n_threads = len({m["thread_id"] for m in emails})
    print(f"Üretildi: {len(emails)} mail, {n_threads} thread → {RAW_EMAILS}")
