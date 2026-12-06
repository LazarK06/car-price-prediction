# Predikcija cene polovnih automobila

Regresioni projekat procenjuje cenu polovnog automobila u dolarima iz tehničkih i opisnih karakteristika oglasa. Skup podataka je `data/cars.csv`, a ciljna promenljiva je `price_usd`.

## Struktura projekta

```text
data/                 Izvorni i ocisceni podaci
notebooks/            EDA i razvoj resenja
src/                  Ciscenje, karakteristike, pipeline, treniranje i evaluacija
models/               Sacuvani trenirani model
reports/              Metrike i primeri predikcija
requirements.txt      Python zavisnosti
```

## Pokretanje

Koristi Python 3.10 ili noviji. U korenskom direktorijumu projekta napravi okruzenje i instaliraj biblioteke:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pokreni korake redom:

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python src/model_comparison.py
python src/model_training.py
python src/model_evaluation.py
python src/predict.py
```

EDA sveska se pokrece sa `jupyter notebook notebooks/01_eda.ipynb`. Sve putanje se racunaju prema korenu projekta, pa komande mogu da se pokrenu iz drugog trenutnog direktorijuma.

## Obrada podataka

Kolone su preimenovane u kratke nazive koji se lakse koriste u Python-u. Redovi bez validne pozitivne cene ili bez godine/kilometraze se uklanjaju; duplikati se uklanjaju. Nemoguce godine i negativna kilometraza tretiraju se kao nedostajuce vrednosti, a zapremina van raspona 500-10.000 cm3 takodje se imputira. Nedostajuci ulazi popunjavaju se unutar pipeline-a: medijanom za numericke, najcescom vrednoscu za kategorijske karakteristike. Time se statistike imputacije uce samo na trening skupu.

Dodate karakteristike su starost vozila, prosecna kilometraza po godini, zapremina u litrima, indikator novijeg vozila, indikator velike kilometraze i kombinacija marke i modela. Kategorije se kodiraju pomocu `OneHotEncoder`-a koji prihvata nepoznate vrednosti, a numericki ulazi se skaliraju.

## Poredjenje i izbor modela

`model_comparison.py` poredi Ridge regresiju, Random Forest i Extra Trees na istom fiksnom trening/test split-u (80/20, `random_state=42`). Izvestavaju se MAE, MSE, RMSE i R2; sortiranje koristi MAE, jer predstavlja prosecnu apsolutnu gresku u dolarima. Finalni model je Extra Trees regresor sa 40 stabala i sacuvan je kao LZMA-kompresovan pipeline zajedno sa pretprocesiranjem.

Na istom test skupu Extra Trees je ostvario MAE od oko **$1,080**, RMSE od oko **$2,560** i R2 od **0.902**. Random Forest je imao MAE oko $1,094, dok je Ridge imao MAE oko $2,188. Rezultati merenja nalaze se u `reports/model_comparison.csv` i `reports/final_metrics.json`. MAE predstavlja prosecno apsolutno odstupanje u dolarima; pojedinacna odstupanja mogu biti veca, posebno za retke ili veoma skupe automobile. Model daje procenu na osnovu istorijskih oglasa, ne garantovanu prodajnu cenu.

## Primer procene

`src/predict.py` sadrzi primer za Volkswagen Golf iz 2014. godine. Za sopstveni oglas pozovi `predict_price` sa recnikom koji sadrzi karakteristike automobila; izostavljene opcione vrednosti se popunjavaju pipeline-om.
