from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MET = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
UNET = json.loads((OUT / "unet" / "metrics.json").read_text(encoding="utf-8"))

NAVY = "17324D"
BLUE = "2677A8"
PALE = "EAF2F7"
GRAY = "52616B"

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)

def setup(doc):
    sec = doc.sections[0]
    sec.top_margin = Inches(.62); sec.bottom_margin = Inches(.62)
    sec.left_margin = Inches(.72); sec.right_margin = Inches(.72)
    styles = doc.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(9.0)
    styles["Normal"].font.color.rgb = RGBColor.from_string("263746")
    styles["Normal"].paragraph_format.space_after = Pt(3.5)
    styles["Normal"].paragraph_format.line_spacing = 1.0
    for name, size in [("Title", 25), ("Heading 1", 15), ("Heading 2", 11)]:
        st = styles[name]; st.font.name = "Aptos Display"; st.font.size = Pt(size)
        st.font.bold = True; st.font.color.rgb = RGBColor.from_string(NAVY)
        st.paragraph_format.space_before = Pt(10); st.paragraph_format.space_after = Pt(4)
    styles["Title"].paragraph_format.space_before = Pt(0)
    styles["Title"].paragraph_format.space_after = Pt(5)
    # Word's built-in Title style may carry a blue bottom border; remove it.
    title_ppr = styles["Title"]._element.get_or_add_pPr()
    borders = title_ppr.find(qn("w:pBdr"))
    if borders is not None:
        title_ppr.remove(borders)
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom"); bottom.set(qn("w:val"), "nil")
    borders.append(bottom); title_ppr.append(borders)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("AI4E  |  Airfoil surrogate")
    run.font.size = Pt(8); run.font.color.rgb = RGBColor.from_string(GRAY)

def title(doc, heading, subtitle):
    p = doc.add_paragraph(style="Title"); p.add_run(heading)
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(12)
    r = p.add_run(subtitle); r.italic = True; r.font.size = Pt(10); r.font.color.rgb = RGBColor.from_string(GRAY)

def bullet(doc, text):
    p=doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after=Pt(2); p.add_run(text); return p

def table(doc, headers, rows, widths=None, font=8.5):
    t=doc.add_table(rows=1, cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style="Table Grid"
    for j,h in enumerate(headers):
        c=t.rows[0].cells[j]; c.text=h; shade(c,NAVY)
        for r in c.paragraphs[0].runs: r.font.bold=True; r.font.color.rgb=RGBColor(255,255,255); r.font.size=Pt(font)
    for i,row in enumerate(rows):
        cells=t.add_row().cells
        for j,val in enumerate(row):
            cells[j].text=str(val); cells[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i%2==0: shade(cells[j],PALE)
            for p in cells[j].paragraphs:
                p.paragraph_format.space_after=Pt(2); p.paragraph_format.space_before=Pt(2)
                for r in p.runs: r.font.size=Pt(font)
        if widths:
            for j,w in enumerate(widths): cells[j].width=Inches(w)
    return t

def add_page_break(doc): doc.add_page_break()

def build_report():
    doc=Document(); setup(doc)
    title(doc,"Surrogate aerodinamico per profili di pala eolica","Coefficienti CL e CD con MLP indipendenti e campo di flusso con U-Net 2D")
    p=doc.add_paragraph()
    r=p.add_run("Risultato in una frase. "); r.bold=True
    p.add_run("Le due reti apprendono relazioni utili nel regime pre-stallo, ma il test su profili mai visti mostra una generalizzazione moderata per CL e insufficiente per CD: il prototipo è soprattutto una lezione di validazione e scelta del dataset.")

    doc.add_heading("Obiettivo e dati", level=1)
    doc.add_paragraph("L’esercizio chiede di stimare la prestazione aerodinamica di un profilo eolico a partire dalle condizioni di flusso e dalla geometria. Ho scelto il database open-access High-Reynolds Wind Turbine Airfoil Database, versione v2, che contiene polari CFD e coordinate per famiglie FFA, DU, FX e OSO.")
    doc.add_paragraph("Sono stati scaricati i coefficienti blended e le geometrie: 75 polari (15 profili × 5 condizioni), con CL e CD in funzione dell’angolo d’attacco. Il blend combina condizioni di transizione libera e completamente turbolente. La prova usa 1.367 righe nell’intervallo −5°…12°, una finestra pre-stallo compatta; ogni riga è un punto di una polarità. La geometria è ricampionata in 32 ordinate sul lato superiore e 32 sul lato inferiore.")

    doc.add_heading("Metodo", level=1)
    doc.add_paragraph("Gli ingressi sono angolo d’attacco, Mach, log10(Re) e 64 ordinate geometriche (67 variabili). Le ordinate sono interpolate su una griglia comune di x tra 0 e 1. Le feature e il target sono standardizzati usando solo il training set.")
    table(doc,["Scelta","Implementazione"],[
        ("Modelli","Due MLP indipendenti, uno per CL e uno per CD; 67 → 128 → 64 → 1, ReLU."),
        ("Split","Per profilo, non per riga: 9 profili train, 3 validation, 3 test. Seed 42."),
        ("Training","AdamW, learning rate 0,001, batch 512, MSE; early stopping sulla validation (patience 25)."),
        ("Metriche","MAE, RMSE e R² sul test; il test non decide epoca o iperparametri.")],font=8.4)
    doc.add_paragraph("Lo split per profilo impedisce che punti della stessa geometria compaiano sia in train sia in test. È una verifica severa: misura la generalizzazione a geometrie non viste, non l’interpolazione tra punti della medesima pala.")

    doc.add_heading("Risultati sul test", level=1)
    cl=MET["models"]["cl"]; cd=MET["models"]["cd"]
    table(doc,["Target","MAE","RMSE","R²","Epoca scelta"],[
        ("CL",f"{cl['test_mae']:.3f}",f"{cl['test_rmse']:.3f}",f"{cl['test_r2']:.3f}",cl["best_epoch"]),
        ("CD",f"{cd['test_mae']:.4f}",f"{cd['test_rmse']:.4f}",f"{cd['test_r2']:.3f}",cd["best_epoch"]),
    ],font=8.5)
    doc.add_paragraph("CL migliora rispetto al baseline costante sul test (MAE 0,563; R² = 0), ma l’errore assoluto resta rilevante. CD ha MAE 0,0040 ma R² = −0,469: il modello è peggiore della previsione costante sul test. Perciò il MAE di CD, da solo, non dimostra un surrogato affidabile.")
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(OUT/"parity_cl.png"),width=Inches(2.75))
    p.add_run().add_picture(str(OUT/"parity_cd.png"),width=Inches(2.75))
    p=doc.add_paragraph("Figura 1. Reale contro predetto sui tre profili di test, esclusi dal training e dalla validation.")
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_together=True
    for r in p.runs: r.italic=True; r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(GRAY)

    doc.add_heading("Estensione con U-Net 2D", level=1)
    doc.add_paragraph("Per predire campi spaziali ho aggiunto un secondo esperimento su un dataset distinto: 436 simulazioni RANS 2D di profili CST/NACA a Re = 4×10⁶, su griglia O strutturata 88×228. Ho scaricato gli archivi train e test necessari (circa 170 MB). Uso solo casi convergenti: 212 per training, 46 per validation e 46 per test. La validation è separata per profilo nel training ufficiale; il test ufficiale tiene fuori geometrie intere.")
    doc.add_paragraph(f"Ogni input contiene x/200, y/200 e angolo d’attacco standardizzato, ripetuto sulla griglia. La U-Net usa encoder-decoder e skip connection, con larghezze 8/16/32/64; produce tre mappe: Ux, Uy e pressione cinematica p. AdamW, batch 8, MSE e early stopping sulla validation; epoca scelta {UNET['best_epoch']}. Normalizzazione calcolata solo sul training.")
    table(doc,["Campo","MAE","RMSE","R² pixelwise"],[
        ("Ux",f"{UNET['metrics']['Ux']['mae']:.4f}",f"{UNET['metrics']['Ux']['rmse']:.4f}",f"{UNET['metrics']['Ux']['r2']:.3f}"),
        ("Uy",f"{UNET['metrics']['Uy']['mae']:.4f}",f"{UNET['metrics']['Uy']['rmse']:.4f}",f"{UNET['metrics']['Uy']['r2']:.3f}"),
        ("p",f"{UNET['metrics']['p']['mae']:.4f}",f"{UNET['metrics']['p']['rmse']:.4f}",f"{UNET['metrics']['p']['r2']:.3f}"),
    ],font=8.1)
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(OUT/"unet"/"example_fields.png"),width=Inches(5.6))
    p=doc.add_paragraph("Figura 2. Caso di test s003, α = 0,8°: campi reali, ricostruzione e errore. Gli assi sono indici della griglia O, non coordinate cartesiane.")
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_together=True
    for r in p.runs: r.italic=True; r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(GRAY)
    doc.add_paragraph("L’R² è calcolato su tutti i nodi e può essere dominato dalla regione esterna quasi uniforme. La figura mostra errori locali nella scia e vicino al profilo: servirebbero metriche pesate per regione e più casi. Questo esperimento usa dati e split diversi dai modelli CL/CD, quindi i risultati non sono confrontabili direttamente.")

    doc.add_heading("Interpretazione e limiti", level=1)
    bullet(doc,"Sono disponibili solo 15 geometrie: migliaia di righe di polarità non equivalgono a migliaia di profili indipendenti.")
    bullet(doc,"La prova lascia fuori tre profili interi; la forte variabilità tra geometrie rende il problema difficile, soprattutto per CD, che ha scala più piccola e distribuzione asimmetrica.")
    bullet(doc,"I coefficienti sono polari CFD 2D. Non rappresentano da soli carichi completi di una pala rotante; per applicazioni di pala servono correzioni 3D e altre condizioni operative.")
    bullet(doc,"La U-Net è addestrata su un secondo dataset con campi 2D; non è una variante dei modelli CL/CD e non usa le stesse righe di dati.")
    doc.add_paragraph("Prossimo passo ragionevole: trasformare il drag (per esempio modellare log(CD)), aumentare il numero di geometrie, confrontare MLP con un baseline fisico semplice e ripetere la validazione su più split per profilo. Qualunque confronto va deciso usando solo validation.")

    doc.add_heading("Conclusione", level=1)
    doc.add_paragraph("Il lavoro risponde al compito con due reti separate e una validazione che evita leakage per geometria. Il risultato è utile per imparare: la rete CL mostra un segnale predittivo, mentre CD non supera il baseline costante secondo R². La conclusione corretta è quindi prototipo didattico, non modello pronto per progettazione.")
    doc.add_heading("Riferimenti", level=1)
    doc.add_paragraph("Papi, F., Melani, P. F., e Bianchini, A. (2026). An open database of high-fidelity, multi-Reynolds airfoil polars for wind turbine blade design. Wind Energy Science, 11, 1123–1145. https://doi.org/10.5194/wes-11-1123-2026. Dataset: https://doi.org/10.5281/zenodo.17639964 (v2; la slide cita la versione v1, 10.5281/zenodo.15706284).")
    doc.add_paragraph("PINNeAPPle contributors (2026). Airfoil RANS campaign, Re = 4×10⁶, 436 runs, dataset v1.0.0.post1, CC BY 4.0. https://doi.org/10.5281/zenodo.23343062.")
    doc.add_paragraph("AI4E lecture 1, slide 90: esercizio di previsione delle prestazioni aerodinamiche; indicazione di reti separate per CL/CD e U-Net facoltativa.")
    doc.save(OUT/"report_airfoil_ai4e.docx")

def build_study():
    doc=Document(); setup(doc)
    title(doc,"Guida orale per il progetto sui profili alari","Concetti, scelte del codice, limiti dei risultati e domande probabili")
    p=doc.add_paragraph(); p.add_run("Come presentarlo. ").bold=True
    p.add_run("Descrivi la pipeline in ordine: domanda → dati → feature → split → due reti → metriche → limiti. La cosa più convincente è spiegare cosa dimostra il test e cosa non dimostra.")
    doc.add_heading("La storia del progetto in 60 secondi",level=1)
    doc.add_paragraph("Ho costruito due MLP indipendenti per stimare CL e CD da geometria e condizioni di flusso, con polari eoliche nel regime pre-stallo. Ho separato i dati per profilo: tre geometrie non entrano mai nel training. CL migliora il baseline costante, CD no (R² negativo). Ho poi aggiunto una U-Net 2D su un dataset RANS distinto, che predice Ux, Uy e pressione da coordinate e angolo d’attacco su griglia O. L’R² pixelwise è alto ma nasconde errori locali nella scia. Sono due esperimenti didattici separati, non modelli pronti alla progettazione.")

    doc.add_heading("Concetti da sapere bene",level=1)
    table(doc,["Concetto","Spiegazione in parole tue"],[
        ("CL e CD","Coefficienti adimensionali di portanza e resistenza. In prima approssimazione dipendono dalla forma, dall’angolo d’attacco e dalle condizioni di flusso."),
        ("Polare","Curva di CL o CD al variare dell’angolo d’attacco, fissati profilo e condizioni, per esempio Re e Mach."),
        ("Reynolds","Re = ρUc/μ. Confronta effetti inerziali e viscosi; influenza strato limite e separazione."),
        ("Mach","Rapporto tra velocità e velocità del suono; diventa rilevante per la comprimibilità."),
        ("MLP","Rete feed-forward a strati densi: ogni neurone combina tutte le feature del livello precedente. Qui produce un numero per riga."),
        ("Standardizzazione","Sottrae la media e divide per deviazione standard. Si fitta solo sul training per evitare che validation/test influenzino la trasformazione."),
        ("U-Net 2D","Architettura encoder-decoder con connessioni skip, tipica di predizioni spaziali pixel-per-pixel. Nel ramo CL/CD mancano target spaziali; per addestrarla servono mappe 2D di riferimento."),
    ],font=8.1)

    doc.add_heading("Perché le scelte metodologiche",level=1)
    doc.add_heading("Due reti indipendenti",level=2)
    doc.add_paragraph("La traccia suggerisce reti dedicate per ciascun coefficiente. CL e CD hanno scale e difficoltà diverse; due modelli permettono di ottimizzare la loss, scalare il target e diagnosticare gli errori separatamente. Una rete multi-output potrebbe condividere rappresentazioni, ma qui non è la scelta assegnata.")
    doc.add_heading("Split per profilo",level=2)
    doc.add_paragraph("Uno split casuale per riga metterebbe, per esempio, α = 3° dello stesso profilo nel train e α = 4° nel test. Il modello potrebbe interpolare quasi la stessa curva e la metrica sembrerebbe migliore senza dimostrare generalizzazione a una geometria nuova. Il group split usa il profilo come gruppo indivisibile.")
    doc.add_heading("Ruolo dei tre insiemi",level=2)
    doc.add_paragraph("Train aggiorna i pesi. Validation sceglie l’epoca tramite early stopping. Test resta chiuso fino alla valutazione finale. Se modifico architettura o iperparametri guardando ripetutamente il test, il test diventa implicitamente parte dello sviluppo e la stima si ottimizza troppo.")

    doc.add_heading("Leggere i numeri senza esagerare",level=1)
    cl=MET["models"]["cl"]; cd=MET["models"]["cd"]
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(2)
    p.add_run(f"CL  MAE {cl['test_mae']:.3f}  |  RMSE {cl['test_rmse']:.3f}  |  R² {cl['test_r2']:.3f}. ").bold=True
    p.add_run("Meglio del baseline costante, ma l’errore resta rilevante.")
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(2)
    p.add_run(f"CD  MAE {cd['test_mae']:.4f}  |  RMSE {cd['test_rmse']:.4f}  |  R² {cd['test_r2']:.3f}. ").bold=True
    p.add_run("R² negativo: peggio della media del test; il MAE va letto rispetto alla scala.")
    doc.add_paragraph("MAE è la media di |y − ŷ|, nella stessa unità del coefficiente. RMSE penalizza di più gli errori grandi. R² = 1 − SSE/SST: zero equivale alla previsione della media del test e un valore negativo significa che gli errori quadratici sono maggiori del baseline. Per CD, la distribuzione è concentrata su valori piccoli: un MAE di 0,004 può sembrare piccolo e tuttavia non superare il baseline.")
    doc.add_paragraph("La validation ha scelto epoca 17 per CL e 25 per CD. Il test include FFA-W3-270, FFA-W3-301 e FFA-W3-360; non ci sono righe di questi profili nel training. Le metriche valgono per questo singolo split e questo intervallo d’angolo.")

    doc.add_heading("Domande probabili e risposte brevi",level=1)
    qa=[
        ("Perché hai scelto questo dataset?","È quello indicato nella traccia e riguarda profili eolici. Ha polari CL/CD, geometrie e condizioni multiple. La v2 aggiorna la v1 collegata nella slide."),
        ("Cosa entra nella rete?","67 feature: α, Mach, log10(Re), 32 ordinate del dorso e 32 del ventre; una riga corrisponde a una condizione di una polare."),
        ("Perché log10(Re)?","Re varia su ordini di grandezza. Il log compatta la scala; poi standardizzo usando solo i dati train."),
        ("Perché non usi la stessa rete per CL e CD?","La consegna raccomanda due reti indipendenti. I target differiscono per scala e distribuzione, quindi posso tarare e valutare ciascuno senza compromessi condivisi."),
        ("Perché non hai usato U-Net?","La U-Net è facoltativa e serve una mappa 2D come target, per esempio velocità o pressione su griglia. Qui il target è una curva di coefficienti, quindi un MLP è coerente. Se avessi campi CFD, userei U-Net 2D; non 3D."),
        ("Perché il test è per profilo?","Per evitare leakage tra punti della stessa polare e misurare il trasferimento a geometrie non viste. È più difficile, ma più rilevante per la generalizzazione geometrica."),
        ("Che cosa indica R² negativo per CD?","La rete fa peggio della predizione costante pari alla media del test, secondo errore quadratico. Il modello CD non è riuscito a generalizzare in questo split."),
        ("Il modello è pronto per progettare una pala?","No. È un prototipo didattico su coefficienti 2D CFD blended e pochi profili. Servono più geometrie, validazione ripetuta e correzioni per rotazione e tridimensionalità."),
        ("Come miglioreresti CD?","Proverei log(CD) dato che CD è positivo e asimmetrico, un baseline fisico, più profili, tuning su validation e split ripetuti per profilo. Terrei il test finale intatto."),
        ("Che cos’è l’early stopping?","Interrompe il training quando la loss validation non migliora per 25 epoche e ripristina i pesi all’epoca migliore. Riduce overfitting senza consultare il test."),
        ("Perché MSE in training e MAE/RMSE/R² in test?","MSE è differenziabile e penalizza gli errori grandi durante ottimizzazione. MAE è intuitivo e robusto, RMSE enfatizza gli outlier e R² confronta con la media."),
        ("Una rete più profonda risolverebbe il problema?","Non è detto. Con pochi gruppi geometrici può aumentare overfitting. Prima servono più profili, baseline e cross-validation; poi confronto controllato su validation."),
        ("Quali dati usa la U-Net?","Un dataset separato di campi RANS 2D su griglia O 88×228, Re=4×10⁶. Dopo il filtro dei casi convergenti restano 212 esempi train, 46 validation e 46 test."),
        ("Qual è l’input e cosa predice la U-Net?","Input: x/200, y/200 e α standardizzato, ripetuti sui nodi. Output: tre campi, Ux, Uy e pressione cinematica p."),
        ("Perché la griglia O va bene per una U-Net?","È una griglia strutturata con dimensione fissa; la mesh si può organizzare in 88×228. x e y sono anche canali di input, così il modello riceve informazione sulla geometria curva."),
        ("L’R² alto significa che il campo è ricostruito perfettamente?","No. È calcolato su tutti i nodi e la regione lontana dal profilo è quasi uniforme. Gli errori locali nella scia e vicino alla parete restano visibili; servono metriche regionali."),
        ("Posso confrontare il suo R² con quello di CL/CD?","No. Cambiano dataset, split, target e significato dei nodi: sono due esperimenti distinti."),
    ]
    for q,a in qa:
        p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(1); p.paragraph_format.keep_with_next=True; r=p.add_run(q); r.bold=True; r.font.color.rgb=RGBColor.from_string(BLUE)
        p=doc.add_paragraph(a); p.paragraph_format.left_indent=Inches(.18); p.paragraph_format.space_after=Pt(5); p.paragraph_format.keep_together=True

    doc.add_heading("Dove guardare nel progetto",level=1)
    doc.add_paragraph("Nel progetto, src/train_models.py contiene il ramo CL/CD e src/train_unet_fields.py la U-Net. I campi sono in data/unet_fields; risultati e pesi sono in outputs/unet. Per ripetere: python src/train_models.py e python src/train_unet_fields.py (seed 42).")
    doc.add_heading("Riferimenti",level=1)
    doc.add_paragraph("Papi, F., Melani, P. F., e Bianchini, A. (2026). Wind Energy Science, 11, 1123–1145. https://doi.org/10.5194/wes-11-1123-2026. Dataset v2: https://doi.org/10.5281/zenodo.17639964.")
    doc.add_paragraph("PINNeAPPle contributors (2026). Airfoil RANS campaign dataset, v1.0.0.post1. https://doi.org/10.5281/zenodo.23343062.")
    doc.save(OUT/"guida_studio_orale_airfoil.docx")

if __name__ == "__main__":
    build_report(); build_study()
