# Synapse

VEX V5 "Override" için kendi otonomunu öğrenen robot simülasyonu. Robot MuJoCo 3D fizik sahasında çalışır; pekiştirmeli öğrenme (TRPO) 15 saniyelik rutini binlerce denemeyle geliştirir.

[English README](README.md)

![Aynı anda 24 deneme, en iyisi net](docs/demo.gif)

## Sonuçlar

Tüm sayılar simülasyondan, eğitimde kullanılmayan başlangıçlardan ve 14 mm oturma toleransıyla alındı. Gerçek robotta henüz denenmedi.

| Model | Eğitim | Test | Sonuç |
|---|---|---|---|
| `models/two_pins_two_toggles` | Elle yazılmış rotayı taklit, sonra RL | 200 başlangıç | **200/200** tam görev (2 pin + 2 toggle, AWP), 70 puan |
| `models/awp_from_scratch` | Yalnızca RL, örnek gösterilmedi | 100'er başlangıçlık iki set | AWP **100/100** ve **99/100**, 55 puan |
| `models/learning_progress` | Yalnızca RL, 10 aşama kaydı | Eğitim günlüğü | 500 bin adımda AWP %0'dan %98'e |

## Başlangıç

```bash
git clone https://github.com/carbone-labs/Synapse
cd Synapse
pip install -r requirements.txt

python watch3d.py --run models/two_pins_two_toggles --no-test    # en iyi modeli izle
python watch3d.py --run models/learning_progress --no-test       # aşama aşama öğrenmesini izle
python evaluate3d.py models/two_pins_two_toggles/stages/stage_010.zip --episodes 200
```

Pencerede: Boşluk duraklatır, Sağ ok sonraki aşama, Aşağı ok baştan, Yukarı ok kamera takibi.

CAD mesh'leri bu depoda dağıtılmadığı için robot basit şekillerle çizilir; fizik aynıdır. Eğitim komutları, ödül, varsayımlar ve dosya listesi [İngilizce README](README.md) içinde.

## Lisans

[Apache 2.0](LICENSE). Üçüncü taraf malzemeler için [NOTICE](NOTICE). VEX Robotics ile bağlantılı değildir.
