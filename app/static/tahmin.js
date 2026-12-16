const form = document.getElementById("tahmin-formu");
const dugme = document.getElementById("tahmin-dugmesi");
const SAYI_ALANLARI = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "FastingBS"];
const ORNEK = {
  Age: 54, Sex: "M", RestingBP: 140, Cholesterol: 239, FastingBS: 0, ChestPainType: "ASY",
  RestingECG: "Normal", MaxHR: 130, ExerciseAngina: "Y", Oldpeak: 1.5, ST_Slope: "Flat",
};

const yaz = (id, metin) => { document.getElementById(id).textContent = metin; };
const yuzde = (oran) => "%" + (oran * 100).toLocaleString("tr-TR", { maximumFractionDigits: 1 });

function formuOku() {
  const istek = {};
  for (const alan of form.querySelectorAll("input, select")) {
    if (alan.validity.badInput) {
      // Tarayıcı, sayı olmayan girdiyi boş gösterir; "bilmiyorum" sanılmasın diye geçersiz olarak yollanır.
      istek[alan.name] = "gecersiz";
    } else if (alan.value === "") {
      istek[alan.name] = null;
    } else {
      istek[alan.name] = SAYI_ALANLARI.includes(alan.name) ? Number(alan.value) : alan.value;
    }
  }
  return istek;
}

function hatalariTemizle() {
  form.querySelectorAll(".hata").forEach((hata) => { hata.textContent = ""; });
  form.querySelectorAll("[aria-invalid]").forEach((alan) => alan.removeAttribute("aria-invalid"));
}

function hatalariGoster(hatalar) {
  for (const { alan, mesaj } of hatalar) {
    const kutu = form.elements[alan];
    if (kutu) {
      kutu.setAttribute("aria-invalid", "true");
      yaz(alan + "-hata", mesaj);
    } else {
      yaz("genel-hata", mesaj);
    }
  }
  form.querySelector("[aria-invalid]")?.focus();
}

function sonucuGizle() {
  // Form değişince eski sonuç ekranda kalıp yeni değerlere aitmiş gibi görünmesin.
  document.getElementById("sonuc-bos").hidden = false;
  document.getElementById("sonuc-icerik").hidden = true;
}

function sonucuGoster(sonuc) {
  const yuksek = sonuc.sonuc === "Yüksek risk";
  yaz("karar", (yuksek ? "▲ " : "▼ ") + sonuc.sonuc);
  document.getElementById("karar").classList.toggle("yuksek", yuksek);
  yaz("olasilik", yuzde(sonuc.olasilik));

  const dolu = document.getElementById("olcek-dolu");
  dolu.style.width = sonuc.olasilik * 100 + "%";
  dolu.classList.toggle("yuksek", yuksek);
  document.getElementById("olcek-esik").style.left = sonuc.esik * 100 + "%";
  yaz("esik-etiketi", "Eşik " + yuzde(sonuc.esik));
  yaz("esik-aciklamasi",
    `Olasılık ${yuzde(sonuc.esik)} ve üzerindeyse sonuç "Yüksek risk" olur. Eşik, hastaları kaçırmamak için düşük tutuldu; bu yüzden yanlış alarm daha sık görülebilir.`);

  const uyarilar = document.getElementById("uyarilar");
  uyarilar.replaceChildren(...sonuc.uyarilar.map((metin) => {
    const satir = document.createElement("li");
    satir.textContent = metin;
    return satir;
  }));
  uyarilar.hidden = sonuc.uyarilar.length === 0;

  const etkenler = document.getElementById("etkenler");
  etkenler.replaceChildren(...sonuc.etkenler.map((etken) => {
    const satir = document.createElement("li");
    const puan = Math.abs(etken.etki * 100).toLocaleString("tr-TR", { maximumFractionDigits: 1 });
    const parcalar = [
      ["", etken.ozellik],
      ["etki", (etken.etki > 0 ? "▲ +" : "▼ −") + puan + " puan"],
      ["deger", etken.deger],
      ["deger etki", etken.etki > 0 ? "olasılığı artırıyor" : "olasılığı azaltıyor"],
    ];
    for (const [sinif, metin] of parcalar) {
      const parca = document.createElement("span");
      parca.className = sinif;
      parca.textContent = metin;
      satir.append(parca);
    }
    return satir;
  }));
  if (sonuc.etkenler.length === 0) etkenler.textContent = "Değerler, sağlıklı grubun tipik değerleriyle aynı.";

  document.getElementById("sonuc-bos").hidden = true;
  document.getElementById("sonuc-icerik").hidden = false;
  document.getElementById("sonuc").focus({ preventScroll: true });
  document.getElementById("sonuc").scrollIntoView({ block: "nearest" });
}

form.addEventListener("submit", async (olay) => {
  olay.preventDefault();
  hatalariTemizle();
  sonucuGizle();
  dugme.disabled = true;
  try {
    const yanit = await fetch("/api/tahmin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formuOku()),
    });
    if (yanit.ok) {
      sonucuGoster(await yanit.json());
    } else if (yanit.status === 422) {
      hatalariGoster((await yanit.json()).hatalar);
    } else {
      yaz("genel-hata", "Sunucuda bir hata oluştu. Lütfen yeniden deneyin.");
    }
  } catch {
    yaz("genel-hata", "Sunucuya ulaşılamadı. Uygulamanın çalıştığından emin olun.");
  } finally {
    dugme.disabled = false;
  }
});

form.addEventListener("input", sonucuGizle);

document.getElementById("ornek-dugmesi").addEventListener("click", () => {
  for (const [ad, deger] of Object.entries(ORNEK)) form.elements[ad].value = deger;
  hatalariTemizle();
  sonucuGizle();
});
