# Surrogate aerodinamico per profili eolici

Progetto didattico per prevedere separatamente CL e CD da geometria del profilo e condizioni di flusso.

## Dati

Il compito nelle slide rimanda alla versione v1 del database High-Reynolds Wind Turbine Airfoil Database (Zenodo 15706284). Qui è stata usata la versione v2 (Zenodo 17639964), con i due archivi necessari:

- `data/BLENDED_COEFFICIENTS.zip`: polari blended con angolo d'attacco, CL, CD e CM.
- `data/GEOMETRY.zip`: coordinate dei profili.

La versione v2 contiene 75 polari per 15 profili e cinque condizioni per profilo. Lo script analizza l'intervallo −5°…12° e salva il dataset tabellare in `outputs/dataset.csv`.

## Esecuzione

```powershell
python -m pip install -r requirements.txt
python src/train_models.py
```

L'addestramento è riproducibile con seed 42. I risultati finiscono in `outputs/`: modelli `.pt`, metriche JSON, predizioni test, grafici delle loss e grafici reale/predetto. `src/build_documents.py` rigenera i due documenti a partire dalle metriche correnti.

## Esperimento U-Net 2D

Per il campo di flusso ho aggiunto un secondo dataset, separato dalle polari eoliche: PINNeAPPle Airfoil RANS Campaign, versione `v1.0.0.post1`, con 436 simulazioni 2D su griglia O strutturata `88 × 228`, a `Re = 4e6`. Sono state scaricate le tre shard train e il test (`data/unet_fields/`, circa 170 MB); i dettagli e la licenza sono in `data/unet_fields/README.md`.

```powershell
python src/train_unet_fields.py
```

Il codice tiene solo i casi `converged`, crea una validation per geometria dal train ufficiale e usa il test ufficiale con forme mai viste. Input: coordinate `x/200`, `y/200` e angolo d'attacco; output: campi `Ux`, `Uy` e pressione cinematica `p`. La U-Net 2D ha larghezze 8/16/32/64 e skip connection. Metriche, pesi e figure vengono salvati in `outputs/unet/`.

Risultati pixelwise sul test: Ux R² 0,975; Uy R² 0,957; p R² 0,917. L'R² globale può essere dominato dalla regione esterna quasi uniforme; osservare `outputs/unet/example_fields.png` per vedere gli errori locali nella scia. Non confrontare queste metriche con quelle CL/CD: dataset e target sono diversi.

## Risultato attuale

Lo split è per geometria (9 profili train, 3 validation, 3 test). Sul test CL raggiunge MAE 0,306, RMSE 0,423 e R² 0,571; CD raggiunge MAE 0,0040, RMSE 0,0058 e R² −0,469. Il risultato CD non supera la baseline costante secondo R². Il report interpreta questo come un prototipo didattico, non un modello pronto per la progettazione.

## Riferimenti

Papi, F., Melani, P. F., & Bianchini, A. (2026). *An open database of high-fidelity, multi-Reynolds airfoil polars for wind turbine blade design*. Wind Energy Science, 11, 1123–1145. https://doi.org/10.5194/wes-11-1123-2026

Dataset v2: https://doi.org/10.5281/zenodo.17639964

PINNeAPPle contributors (2026). Airfoil RANS campaign (OpenFOAM v1912 simpleFoam, k-omega SST, Re 4e6, 436 runs). Dataset v1.0.0.post1. https://doi.org/10.5281/zenodo.23343062
