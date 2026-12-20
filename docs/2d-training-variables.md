# Eğitim için gerekli değişkenler (VEX V5 Override, TRPO)

TRPO = Trust Region Policy Optimization (güven bölgesi politika optimizasyonu): her güncellemede politikanın eski politikadan
KL ayrışmasını (Kullback–Leibler divergence, iki olasılık dağılımı arasındaki fark ölçüsü) `target_kl` ile sınırlar; bu yüzden
öğrenme adımı büyüklüğünü (learning rate) elle ayarlamak yerine güven bölgesi boyutunu ayarlarsın.
RL = Reinforcement Learning (pekiştirmeli öğrenme). MDP = Markov Decision Process (durum, aksiyon, ödül, geçiş tanımı).

## 1. Problemin tanımı (MDP)

| Öğe | Değer |
|---|---|
| Kontrol frekansı | 20 Hz (her adım 0,05 s) |
| Bölüm uzunluğu | `awp`/`auton`: 15 s = 300 adım. `skills`: 60 s = 1200 adım |
| Sonlanma | Süre dolunca `terminated=True` (oyun biter; gözlemde kalan süre var, o yüzden truncation değil) |
| İndirim (gamma) | 0,995 (çok uzun ufuk yok, 300 adım) |

### Aksiyon uzayı (5 boyut, sürekli, [−1, 1])
| İndeks | Anlam |
|---|---|
| 0 | Sol tekerlek hız komutu (tank sürüş) |
| 1 | Sağ tekerlek hız komutu |
| 2 | Intake (pin alma) – 0,3 üstü = açık; loader'dan da pin çeker |
| 3 | Score (bırak) – 0,3 üstü: menzildeki goal'e yerleştir, goal yoksa pin'i yere bırak |
| 4 | Toggle çevirme – 0,3 üstü: menzildeki toggle'ı kendi rengine çevir |

### Gözlem uzayı (134 boyut)
| Aralık | İçerik | Boyut |
|---|---|---|
| 0–6 | Robot konumu x,y (saha yarısına bölünmüş), cos(yaw), sin(yaw), ileri hız, yan hız, açısal hız | 7 |
| 7 | Kalan süre oranı | 1 |
| 8–12 | Envanter: RY, BY, YY, RB sayıları (kapasiteye bölünmüş) + toplam doluluk | 5 |
| 13–16 | 4 toggle durumu (+1 kırmızı, 0 nötr, −1 mavi) | 4 |
| 17–58 | En yakın 6 serbest pin: robot çerçevesinde dx, dy, tür (one-hot RY/BY/YY/RB), geçerlilik | 42 |
| 59–94 | 9 goal: robot çerçevesinde dx, dy, bizim skorlanan yarım sayısı, kalan kapasite | 36 |
| 95–102 | 4 toggle'ın robot çerçevesinde dx, dy | 8 |
| 103–114 | 4 aktif loader: dx, dy, kalan stok | 12 |
| 115–118 | Partner: dx, dy, partnerin skorladığı pin oranı, partner var mı | 4 |
| 119–121 | AWP ilerlemesi: yarım sayısı/eşik, goal sayısı/eşik, ihlal bayrağı | 3 |
| 122–133 | 12 ışın (ray cast) mesafesi: duvar/goal/partner/pin'e uzaklık | 12 |

Gözleme gürültü eklenir (odometri hatası: ±1,5 cm, ±1°). `VecNormalize` ile gözlem normalleştirilir.

## 2. Ödül terimleri (`config.py` içinde)

| Terim | Varsayılan | Ne zaman |
|---|---|---|
| `r_time` | −0,005 | her adım |
| `r_intake` | +1,0 | sahadan pin alınca |
| `r_loader` | +0,5 | loader'dan pin alınca |
| `r_score_per_point` | +0,10 / puan (awp modunda ×0,3) | bizim skorladığımız puan artınca (kırmızı yarım 5, sahipli sarı yarım 10) |
| `r_toggle_set` | +1,5 | toggle kırmızıya dönünce |
| `r_awp_progress` | +4,0 × ilerleme farkı | AWP ilerlemesi artınca (partner katkısı dahil) |
| `r_awp_bonus` | +30 (auton'da ×0,4) | bölüm sonunda AWP kazanılırsa |
| `r_midfield_end` | +2,0 | skills/auton'da Midfield'da bitirirse |
| `r_violation` | −20 | otonomda Autonomous Line'ı geçerse |
| `r_perimeter_end` | −8 | otonom bitişinde çevre duvara temas ederse (AWP'yi öldürür) |
| `r_collision_partner` | −2 | partnerle yeni çarpışma |
| `r_wall_contact_step` | −0,02 | duvara temas eden her adım |
| `r_action_rate` | −0,01 × Σ|aₜ − aₜ₋₁| | aksiyon sarsıntısı cezası |
| `r_shaping` | 0,5 | potansiyel tabanlı yönlendirme: hedef pin/goal'e yaklaşma (gamma ile tutarlı, optimal politikayı bozmaz) |

Her bölümde izlenecek metrikler (eğitim betiği TensorBoard'a yazar): `task/awp` (AWP oranı), `halves`, `goals_ok`, `points`,
`violation`, `perimeter_touch`, `agent_pins_scored`.

## 3. TRPO hiperparametreleri (başlangıç değerleri, `train_trpo.py`)

| Parametre | Değer | Açıklama |
|---|---|---|
| `n_steps` | 2048 / ortam | güncelleme başına toplanan adım (2 ortamla 4096) |
| `batch_size` | 256 | critic (değer fonksiyonu) minibatch boyutu |
| `gamma` | 0,995 | indirim |
| `gae_lambda` | 0,95 | GAE = Generalized Advantage Estimation (avantaj tahmini yumuşatma) |
| `target_kl` | 0,01 | güven bölgesi boyutu; kararsızsa 0,005'e indir, yavaşsa 0,02'ye çıkar |
| `cg_max_steps`, `cg_damping` | 15, 0,1 | conjugate gradient (eşlenik gradyan) iterasyonu ve sönümleme |
| `n_critic_updates` | 10 | her TRPO adımında critic epoch sayısı |
| `line_search_*` | 0,8 / 10 | çizgi araması: KL sınırı aşılırsa adımı küçült |
| `learning_rate` | 1e-3 | yalnızca critic için |
| ağ | pi [256,256], vf [256,256], tanh | ayrı aktör ve critic ağları |
| `VecNormalize` | gözlem + ödül | `clip_obs=10` |
| Toplam adım | AWP için 3–5 milyon, skills için 5–10 milyon (öneri) | 2 çekirdekte ~560 adım/sn → 5M ≈ 2,5 saat |

## 4. Domain randomization (alan rastgeleleştirme, sim-to-real için)

| Değişken | Aralık |
|---|---|
| Başlangıç konumu / yönü | ±3 cm / ±3° |
| Pin konumları | ±3 cm |
| Tekerlek hız ölçeği | ±%10, adım başına %3 gürültü |
| Zemin sürtünmesi | 0,6 – 1,2 |
| Gözlem gürültüsü (odometri) | ±1,5 cm / ±1° |
| Aksiyon gecikmesi | 0–1 adım (0–50 ms) |
| Intake başarı olasılığı | 0,85 – 1,0 (kaçırırsa pin itilir) |
| Başlangıç yeri | `bottom` veya `top` |
| Partner kartı | `none`, `score_only`, `toggle_and_score` rastgele; ayrıca %10 + (1−güvenilirlik) olasılıkla partner bir anda durur |

## 5. Önerilen müfredat (curriculum)
1. **Aşama 1** (`--stage 1`): partner yok, rastgelelik kapalı → temel döngüyü öğrenir (toggle → pin al → goal'e koy).
2. **Aşama 2** (`--stage 2`): partner kartları + rastgelelik açık. Aşama 1 modelinden `--resume` ile devam et.
3. **Aşama 3:** `awp_halves=7`, `awp_goals=3` ile Region/Signature eşikleri; sonra `--mode auton` ile puan odaklı; sonra `--mode skills`.
4. Gerçek robotla ölçüp `config.py`'daki robot sabitlerini güncelle ve politikayı yeniden eğit.

## 6. Gerçeğe aktarırken kalibre edilmesi gerekenler
`v_max`, `accel_max`, `track_width_m`, robot kütlesi, intake bölgesi (`intake_zone_*`), `score_reach`, `toggle_reach`, `loader_delay_s`,
pin ve goal ölçüleri, goal kapasitesi (`goal_capacity_pins`), toggle davranışı (`toggle_mode`). Bu sabitlerin hepsi
`vex_override_env/config.py` dosyasında; saha yerleşimi `field_layout.json` içinde.
