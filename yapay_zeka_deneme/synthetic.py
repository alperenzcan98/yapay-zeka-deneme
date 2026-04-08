"""Sentetik şirket içi e-posta üretimi (ilet zinciri, imza, uyarı metinleri dahil)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

from .config import DATA_DIR, RAW_SYNTHETIC, TRAIN_JSONL, VAL_JSONL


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

BODY_SNIPPETS = [
    "Merhaba ekip, toplantıyı yarın saat {saat} olarak öne çekiyoruz. Katılım linki aynı.",
    "Ekteki Excel'deki kalemleri hafta sonuna kadar kontrol eder misiniz?",
    "VPN profilini IT portalından yeniden indirmeniz gerekiyor; ticket açtım.",
    "İzin talebiniz sistemde onaylandı; takvimde blok oluşturuldu.",
    "Backlog önceliklerini P0/P1 olarak işaretledim; review'da konuşalım.",
    "Sözleşmenin 4. maddesindeki ceza koşullarını hukuk ile hizaladık.",
    "Pazar gecesi 02:00–04:00 arası üretim ortamında kısa kesinti olacak.",
    "Yeni aday için teknik mülakatı Çarşamba öğleden sonra planlıyoruz.",
    "Dünkü kesinti için kök neden analizi ekte; aksiyon maddeleri atandı.",
    "Lütfen bu hafta sonuna kadar geri bildirimlerinizi iletin.",
]

SIGNATURES = [
    "\n--\n{ad} {soyad}\n{departman} | {lokasyon}\n{email}",
    "\nSaygılarımla,\n{ad}\n{departman}",
    "\nİyi çalışmalar,\n{ad} {soyad}\n{email}",
]

DISCLAIMERS = [
    "\n\n[Bu ileti gizlidir ve yalnızca alıcıları içindir.]",
    "\n\n---\nŞirket içi kullanım içindir; dışarı aktarım yasaktır.",
    "\n\n(Tarafınıza yanlışlıkla ulaştıysa lütfen göndereni bilgilendirin.)",
]

HEADER_TEMPLATES = [
    "Kimden: {kimden}\nKime: {kime}\nTarih: {tarih}\nKonu: {konu}\n",
    "From: {email_from}\nTo: {email_to}\nDate: {tarih}\nSubject: {konu}\n",
]


def _email_local(name: str, surname: str) -> str:
    """ASCII-yakın yerel parça; maketrans ile kodlama/uzunluk hatalarından kaçınılır."""
    s = (name + surname).lower()
    for src, dst in (
        ("ı", "i"),
        ("İ", "i"),
        ("ğ", "g"),
        ("Ğ", "g"),
        ("ü", "u"),
        ("Ü", "u"),
        ("ş", "s"),
        ("Ş", "s"),
        ("ö", "o"),
        ("Ö", "o"),
        ("ç", "c"),
        ("Ç", "c"),
    ):
        s = s.replace(src, dst)
    slug = "".join(c for c in s if c.isalnum())
    return f"{(slug or 'kullanici')[:12]}@sirket.local"


def _forward_block(
    kimden_ad: str,
    kimden_soyad: str,
    kime_ad: str,
    kime_soyad: str,
    konu: str,
    tarih: str,
    body: str,
    style: int,
) -> str:
    ef = _email_local(kimden_ad, kimden_soyad)
    et = _email_local(kime_ad, kime_soyad)
    if style == 0:
        sep = "---------- İletilen ileti ---------"
        head = HEADER_TEMPLATES[0].format(
            kimden=f"{kimden_ad} {kimden_soyad} <{ef}>",
            kime=f"{kime_ad} {kime_soyad} <{et}>",
            tarih=tarih,
            konu=konu,
        )
    else:
        sep = "-----Orijinal ileti-----"
        head = HEADER_TEMPLATES[1].format(
            email_from=ef,
            email_to=et,
            tarih=tarih,
            konu=konu,
        )
    return f"{sep}\n{head}\n{body.strip()}\n"


def _noise_prefix() -> str:
    bits = [
        "[ÖNEMLİ]",
        "[ACİL DEĞİL]",
        "[Sistem tarafından eklendi]",
    ]
    return random.choice(bits) + "\n\n"


def _noise_suffix(sig: str, disc: str) -> str:
    extra = random.choice(["", "\nGönderildi: Outlook iOS", "\n—\nMobil imza"])
    return sig + disc + extra


def build_thread(depth: int, rng: random.Random) -> Tuple[str, str, str]:
    """İlet zinciri: (messy_full, clean_core, thread_id)."""
    tid = f"thr-{rng.randint(100000, 999999)}"
    konu = rng.choice(SUBJECTS)
    saat = f"{rng.randint(9, 17):02d}:{rng.choice(['00', '15', '30', '45'])}"

    clean_parts: List[str] = []
    bodies_stack: List[str] = []

    for i in range(depth):
        ad, soyad = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        dep, loc = rng.choice(DEPTS), rng.choice(LOCS)
        snippet = rng.choice(BODY_SNIPPETS).format(saat=saat)
        core = f"{snippet}\n"
        clean_parts.append(
            f"[{ad} {soyad} — {dep}] {snippet.strip()}"
        )
        bodies_stack.append((ad, soyad, dep, loc, core))

    # En içteki mesajdan dışa doğru ilet birleştir
    messy_inner = bodies_stack[0][4]
    tarih_base = f"{rng.randint(1, 28)}.{rng.randint(1, 12)}.2025 {rng.randint(8, 18)}:{rng.randint(10, 59):02d}"

    full = messy_inner
    for j in range(1, depth):
        prev_ad, prev_soy = bodies_stack[j - 1][0], bodies_stack[j - 1][1]
        ad_j, soy_j = bodies_stack[j][0], bodies_stack[j][1]
        inner_body = full
        full = bodies_stack[j][4] + _forward_block(
            prev_ad, prev_soy, ad_j, soy_j, konu, tarih_base, inner_body, rng.randint(0, 1)
        )

    # Dış katman: başlık + gürültü
    outer_ad, outer_soy = bodies_stack[-1][0], bodies_stack[-1][1]
    dep, loc = bodies_stack[-1][2], bodies_stack[-1][3]
    email = _email_local(outer_ad, outer_soy)
    head = HEADER_TEMPLATES[0].format(
        kimden=f"{outer_ad} {outer_soy} <{email}>",
        kime="ekip@sirket.local",
        tarih=tarih_base,
        konu=konu,
    )
    sig = rng.choice(SIGNATURES).format(
        ad=outer_ad, soyad=outer_soy, departman=dep, lokasyon=loc, email=email
    )
    disc = rng.choice(DISCLAIMERS) if rng.random() > 0.3 else ""

    messy = ""
    if rng.random() > 0.5:
        messy += _noise_prefix()
    messy += head + "\n" + full.strip()
    messy += _noise_suffix(sig, disc)

    clean_core = "\n".join(reversed(clean_parts))
    return messy.strip(), clean_core.strip(), tid


def generate_dataset(n_samples: int, seed: int = 42) -> List[dict]:
    rng = random.Random(seed)
    rows: List[dict] = []
    for _ in range(n_samples):
        depth = rng.randint(1, 4)
        messy, clean, tid = build_thread(depth, rng)
        rows.append(
            {
                "thread_id": tid,
                "messy": messy,
                "clean": clean,
                "meta": {"depth": depth},
            }
        )
    return rows


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def train_val_split(rows: List[dict], val_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    shuffled = rows.copy()
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_ratio))
    return shuffled[n_val:], shuffled[:n_val]


def main_generate() -> None:
    p = argparse.ArgumentParser(description="Sentetik e-posta veri seti üret")
    p.add_argument("--samples", type=int, default=1500, help="Örnek sayısı")
    p.add_argument("--seed", type=int, default=42)
    ns = p.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = generate_dataset(ns.samples, ns.seed)
    write_jsonl(RAW_SYNTHETIC, rows)
    train, val = train_val_split(rows, 0.1, ns.seed)
    write_jsonl(TRAIN_JSONL, train)
    write_jsonl(VAL_JSONL, val)
    print(f"Yazıldı: {RAW_SYNTHETIC} ({len(rows)} satır)")
    print(f"Train: {len(train)}, Val: {len(val)}")


if __name__ == "__main__":
    main_generate()
