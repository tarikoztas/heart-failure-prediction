const sayi = (deger, basamak = 3) =>
  deger.toLocaleString("tr-TR", { minimumFractionDigits: basamak, maximumFractionDigits: basamak });
const enBuyuk = (liste, alan) => liste.reduce((a, b) => (b[alan] > a[alan] ? b : a));

function tabloyuDoldur(id, satirlar) {
  document.getElementById(id).replaceChildren(...satirlar.map(({ hucreler, vurgulu }) => {
    const satir = document.createElement("tr");
    if (vurgulu) satir.className = "final";
    hucreler.forEach((metin) => { satir.insertCell().textContent = metin; });
    return satir;
  }));
}

function yorumlariHazirla(bilgi) {
  const final = bilgi.optimizasyon.find((satir) => satir.model === bilgi.model);
  const testBirincisi = enBuyuk(bilgi.karsilastirma, "roc_auc");
  const enCokKazanan = enBuyuk(bilgi.optimizasyon, "kazanc");
  const [varsayilan, secilen] = bilgi.final_test;
  const testKisi = varsayilan.dogru_negatif + varsayilan.yanlis_pozitif
    + varsayilan.yanlis_negatif + varsayilan.dogru_pozitif;

  const yorumlar = [
    `Final model ${bilgi.model}: eğitim setindeki çapraz doğrulamada en yüksek ROC-AUC'yi (${sayi(final.sonra_ortalama)}) aldı.`,
    `Test setinde ${testKisi} kişi var; tek bir kişi accuracy'yi yaklaşık ${sayi(100 / testKisi, 1)} puan oynatır. Küçük farklar kesin üstünlük sayılmaz.`,
    `Optimizasyon en çok ${enCokKazanan.model} modeline yaradı (${sayi(enCokKazanan.once_ortalama)} → ${sayi(enCokKazanan.sonra_ortalama)}).`,
    `Eşik 0,50 yerine ${sayi(secilen.esik, 2)} olunca kaçırılan hasta ${varsayilan.yanlis_negatif} kişiden ${secilen.yanlis_negatif} kişiye indi; yanlış alarm ise ${varsayilan.yanlis_pozitif} kişiden ${secilen.yanlis_pozitif} kişiye çıktı.`,
  ];
  if (testBirincisi.model !== bilgi.model) {
    yorumlar.splice(1, 0,
      `Testte en yüksek ROC-AUC ${testBirincisi.model} modelinde (${sayi(testBirincisi.roc_auc)}). Final model yine de değiştirilmedi: teste bakıp model seçmek, testi tarafsız bir ölçü olmaktan çıkarırdı.`);
  }
  return yorumlar;
}

async function sayfayiDoldur() {
  const yanit = await fetch("/api/model-bilgisi");
  if (!yanit.ok) throw new Error("Model bilgisi alınamadı");
  const bilgi = await yanit.json();

  tabloyuDoldur("test-tablosu", bilgi.karsilastirma.map((s) => ({
    hucreler: [s.model, sayi(s.accuracy), sayi(s.precision), sayi(s.recall), sayi(s.f1), sayi(s.roc_auc)],
    vurgulu: s.model === bilgi.model,
  })));
  tabloyuDoldur("optimizasyon-tablosu", bilgi.optimizasyon.map((s) => ({
    hucreler: [
      s.model,
      `${sayi(s.once_ortalama)} ± ${sayi(s.once_std)}`,
      `${sayi(s.sonra_ortalama)} ± ${sayi(s.sonra_std)}`,
      "+" + sayi(s.kazanc),
    ],
    vurgulu: s.model === bilgi.model,
  })));
  tabloyuDoldur("esik-tablosu", bilgi.final_test.map((s) => ({
    hucreler: [sayi(s.esik, 2), sayi(s.recall), sayi(s.precision), s.yanlis_negatif, s.yanlis_pozitif],
    vurgulu: s.esik === bilgi.esik,
  })));
  document.getElementById("yorum").replaceChildren(...yorumlariHazirla(bilgi).map((metin) => {
    const satir = document.createElement("li");
    satir.textContent = metin;
    return satir;
  }));
}

sayfayiDoldur().catch(() => {
  document.getElementById("yukleme-hatasi").textContent = "Sonuçlar yüklenemedi. Sayfayı yenileyin.";
});
