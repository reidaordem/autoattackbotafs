# autoattackbotafs

Bot de auto-attack para o Anime Fighters Simulator usando **só visão computacional
clássica + ML clássico**: HSV para achar candidatos, HOG + SVM/MLP para validar, e
geometria de câmera para ir da barra de vida ao corpo do mob.

```
frame ──► HSV (cor da barra) ──► fundir fragmentos ──► candidatos (alto recall)
                                                           │
                    janela em unidades de h ◄──────────────┘
                           │
                    HOG + hist HSV + geometria ──► SVM / MLP ──► barra de mob? (alta precision)
                                                                    │
                    corpo = barra + razões em "alturas de barra" ◄──┘
                           │
                    escolher alvo (grudar no atual / maior barra) ──► clicar
```

## Por que a barra de vida resolve o problema antigo

Nas suas imagens, os mobs de roupa preta ("Secret Society") somem no HSV e quebram
os contornos. A barra não: medi nas duas imagens e ela fica sempre em
**H ≈ 72–76, S 110–190, V 140–190** (HSV do OpenCV). Achando a barra com cor e
projetando o corpo para baixo, a roupa do mob deixa de importar.

Rodando `tools/debug_view.py` nas suas duas imagens, **todos os mobs marcados por você
foram achados**, inclusive os pretos, e a caixa projetada do corpo encaixou.

Dois detalhes que apareceram ao medir:

1. **O texto "107K/107K HP" corta a máscara em vários pedaços**, e um mob passando na
   frente (oclusão) também corta. Por isso `candidates.py` funde fragmentos com a mesma
   altura e na mesma linha.
2. **Use a ALTURA da barra (h), nunca a largura.** A parte verde encolhe quando o mob
   perde HP; a altura fica igual. Toda medida do projeto é em "alturas de barra".

## Os 4 desafios

### 1. Tamanho da barra × distância da câmera

O Roblox é uma câmera pinhole com FOV vertical padrão de 70°:

```
h_px = f · H_studs / Z          f = (altura_da_tela / 2) / tan(FOV / 2)
```

`Z` é a profundidade do mob até a câmera. Ou seja, **h é inversamente proporcional à
distância**: o produto `h_px · Z` é constante. Basta **uma** medição (um mob a uma
distância conhecida) para achar `H_studs = h_px · Z / f`; daí `Z = f · H_studs / h_px`
para qualquer barra (`afs/geometry.py:depth_studs`).

Para testar se vale mesmo, anote h em várias distâncias e plote `1/h × distância`: tem
que dar uma reta. Se ela entortar quando o mob está longe, existe um tamanho mínimo
em pixels na BillboardGui.

### 2. Barra × corpo do mob

A barra e o corpo estão praticamente na mesma profundidade Z, então **os dois encolhem
juntos**: `corpo_px / barra_px` não depende da distância. Por isso `GeometryConfig`
guarda razões (gap, altura e largura do corpo, tudo em h), não pixels.

Um porém importante: o espaço entre a barra e a cabeça é um deslocamento **vertical no
mundo**, e ele encurta conforme a câmera olha mais de cima (pitch). A barra é billboard
(sempre de frente para a câmera) e não encurta. Na sua imagem 2 dá para ver isso: no
mob "Hanah" a cabeça encosta na barra. Então o `gap_ratio` varia com o pitch, e por
isso o bot clica no meio do tronco (`click_frac`) em vez de clicar logo abaixo da barra.

Os valores padrão eu medi à mão no "Summoner" (gap ≈ 1.2h, corpo ≈ 5.5h, largura ≈ 3.2h).
Para medir de verdade:

```bash
python -m tools.annotate_body data/candidates --n 150
```

```bash
python -m tools.calibrate_geometry data/candidates --plot
```

O calibrador mostra a mediana, a dispersão (CV) e uma regressão `razão ~ log(h)`. Se a
inclinação der ~0, está **provado com os seus dados** que a razão não depende da
distância. Mobs gigantes aparecem na lista de outliers; se formarem um grupo próprio,
eles ganham uma razão própria.

### 3. Quantos studs muda um zoom

O zoom muda a distância câmera → personagem (`d`). Para um mob parado, `Z` muda do
mesmo `Δd`. Então, para o mesmo mob antes (h₁) e depois (h₂) de um "tick" de zoom:

```
Δd = f · H_studs · (1/h₂ − 1/h₁)
```

Meça em vários mobs e vários ticks e faça a média. Assim você descobre se o passo é
constante (aditivo) ou proporcional (multiplicativo). Não sei qual dos dois o AFS usa,
então essa é para você medir.

**Spoiler honesto: o bot não precisa de studs para clicar.** Tudo funciona em pixels
relativos a h. Studs só servem se você quiser priorizar alvos por distância real ou
checar o alcance de ataque.

### 4. Ruído dos fighters equipados

- A subtração de fundo (`absdiff`) que o Gemini sugeriu **não funciona com câmera
  móvel**: o fundo muda a cada frame.
- Se os fighters **não têm barra verde**, eles nunca viram candidatos e o HSV já elimina
  eles de graça. Verifique isso primeiro com `debug_view`.
- Se eles têm algo verde (barra, aura, skill), viram **negativos** no classificador.
  Por isso é essencial gravar sessões **com fighters equipados**.
- Fighters na frente do mob podem receber o clique. Vale observar no `--dry-run`.

## Dataset e overfitting (a parte de ML)

Ter 5 mil imagens não resolve tudo, porque **frames vizinhos são quase a mesma imagem**.
Se você fizer um `train_test_split` aleatório, o frame 100 cai no treino e o 101 no
teste, e o modelo "acerta" por memória. A métrica fica linda e mente. A solução é
**validação por grupo**: cada sessão gravada é um grupo, e um grupo inteiro fica no
teste (`StratifiedGroupKFold`). Rode `train.py --random-split` para ver as duas
métricas lado a lado.

O risco maior do seu dataset é a **falta de variedade**, não a quantidade: um mapa só e
sem fighters quase não gera negativos. O modelo não aprende a rejeitar o que nunca viu.
Grave sessões curtas e variadas (uma pasta por sessão, com `tools/record.py`):

| Sessão | Por quê |
|---|---|
| Mapas com grama/água/neon verde | negativos difíceis para o HSV |
| Fighters equipados | o ruído que te preocupa |
| Usando skills/efeitos | partículas coloridas |
| Mobs com HP baixo | barra curta, talvez de outra cor |
| Zoom máximo/mínimo, câmera de cima e de lado | escala e pitch |
| Mobs gigantes / bosses | outra escala de barra |

Métricas (o `train.py` explica isso na docstring):

- **Precision**: dos cliques, quantos eram mob. É a que mais importa num bot que clica.
- **Recall**: dos mobs, quantos foram achados. Perder um mob num frame custa pouco,
  porque no frame seguinte ele está lá de novo.
- **AP**: área da curva precision×recall, independente do limiar. É o que usamos para
  comparar modelos. O limiar final é escolhido para bater `--target-precision`.
- **`errors_*.csv`**: os falsos positivos e falsos negativos out-of-fold. **Abra os crops
  dessa lista.** É olhando os erros que você descobre o que falta no dataset.

## Passo a passo

```bash
pip install -r requirements.txt
```

0) Ver o gerador funcionando (sem modelo nenhum):

```bash
python -m tools.debug_view dataset/ --out debug/
```

1) Extrair candidatos. Se suas imagens estão numa pasta só, use blocos de frames
consecutivos como grupos:

```bash
python -m tools.extract_candidates dataset/ --out data/candidates --group-by block:300
```

2) Rotular em grade (clique alterna, espaço avança):

```bash
python -m tools.label_grid data/candidates
```

3) Treinar e comparar modelos:

```bash
python -m tools.train data/candidates --out models/bar.joblib --random-split
```

4) Rotular o resto com o modelo pré-preenchendo (você só corrige os erros):

```bash
python -m tools.label_grid data/candidates --model models/bar.joblib
```

5) Calibrar a geometria (veja o desafio 2).

6) Testar sem clicar, depois pra valer (F6 liga/desliga, F7 sai):

```bash
python bot.py --model models/bar.joblib --dry-run
```

```bash
python bot.py --model models/bar.joblib
```

Para testar offline num vídeo gravado, use `--video arquivo.mp4 --dry-run`.

## Estrutura

```
afs/config.py        todos os parâmetros (salva/carrega config.json)
afs/candidates.py    HSV → máscara → fusão de fragmentos → candidatos
afs/features.py      janela em unidades de h → HOG + hist HSV + geometria
afs/geometry.py      barra → corpo/clique; pinhole e profundidade em studs
afs/detector.py      junta tudo; sem modelo roda em modo heurístico
afs/winio.py         mouse/teclado no Windows via ctypes (DPI-aware)
bot.py               loop de captura (mss), escolha de alvo e clique
tools/               record, extract_candidates, label_grid, train,
                     annotate_body, calibrate_geometry, debug_view
tests/               testes com barra sintética (texto cortando a barra etc.)
```

## Experimentos para você fazer

- **Ablação**: `--no-color`, `--no-geom`, `--no-clahe`. O HOG sozinho segura? A cor
  ajuda ou deixa o modelo dependente do mapa?
- **Parâmetros do HOG** (`FeatureConfig`): `pixels_per_cell` 4 vs 8, janela 96×32 vs 64×16.
  Barras de longe têm h≈6 px; elas estão sendo ampliadas muito?
- **SVM × MLP**: com poucos negativos o SVM linear costuma ganhar; com muitos e variados,
  a MLP pode passar na frente. Compare o AP por grupo.
- **Tracking**: hoje o bot gruda no alvo por proximidade. Um filtro de Kalman simples
  deixaria o clique mais estável com o mob andando.

> Automação vai contra os termos do Roblox. Use numa conta alternativa.
