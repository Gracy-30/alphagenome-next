import io
from pathlib import Path
import pandas as pd
import numpy as np
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

app = FastAPI(title="AlphaGenome Local Track Score Browser (AG1 & AG2)")

META_COLS = {
    "Gene", "SNP_ID", "Chromosome", "Position", "Strain",
    "Full_Strain_List", "Strain_Count",
    "Ref", "Alt", "Category", "Variation Type", "Scoring_Error"
}

TISSUE_SYNONYMS = {
    "brain": ["brain", "cortex", "hippocampus", "cerebellum", "neuron", "neural", "forebrain", "midbrain", "hindbrain", "astrocyte"],
    "heart": ["heart", "cardiac", "cardiomyocyte", "ventricle", "atrium", "aorta"],
    "lung": ["lung", "pulmonary", "bronch", "alveol", "trachea"],
    "liver": ["liver", "hepat", "bile"],
    "pancreas": ["pancrea", "islet", "beta_cell", "acinar"],
    "spleen": ["spleen", "splen", "lymph", "thymus", "bone_marrow"],
    "kidney": ["kidney", "renal", "nephr", "glomerul"],
    "testis": ["testis", "testes", "testicular", "sperm", "germ", "gonad", "ovary", "ovarian", "oviduct", "epididymis", "uterus", "placenta", "mammary", "prostate", "reproductive"],
}

AG2_FILES = {
    "ag2_repro_mlh3": "AG2_Mlh3_Reproductive_Deduplicated.csv",
    "ag2_repro_rnf212": "AG2_Rnf212_Reproductive_Deduplicated.csv",
    "ag2_all_mlh3": "AG2_Mlh3_ALL_TRACKS_Deduplicated.csv",
    "ag2_all_rnf212": "AG2_Rnf212_ALL_TRACKS_Deduplicated.csv",
}


def find_file(filename: str) -> Path | None:
    base = Path(__file__).parent
    for d in [base / "examples", base, Path(r"C:\Users\granc")]:
        p = d / filename
        if p.exists():
            return p
    return None


def serialize_dataframe(df: pd.DataFrame, total_available: int | None = None) -> dict:
    track_cols = [c for c in df.columns if c not in META_COLS]
    meta_present = [c for c in df.columns if c in META_COLS]
    clean_df = df.replace({np.nan: None})
    return {
        "rows": clean_df.to_dict(orient="records"),
        "meta_cols": meta_present,
        "track_cols": track_cols,
        "total_available_tracks": total_available or len(track_cols),
    }


def get_builtin_fallback(example_id: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    if example_id == "human_variants":
        snps = [
            ("BRCA1", "rs80357906", "chr17", 43091983, "A", "G", "Missense"),
            ("BRCA1", "rs1799950", "chr17", 43092418, "T", "C", "Missense"),
            ("TP53", "rs1042522", "chr17", 7676154, "G", "C", "Missense"),
        ]
        tissues = [
            "liver_RNA-seq_scorer", "brain_ATAC-seq_scorer",
            "heart_DNase-seq_scorer", "lung_ChIP-seq_scorer",
            "pancreas_RNA-seq_scorer", "kidney_ATAC-seq_scorer",
        ]
        rows = []
        for g, snp, ch, pos, ref, alt, cat in snps:
            rec = {"Gene": g, "SNP_ID": snp, "Chromosome": ch, "Position": pos, "Ref": ref, "Alt": alt, "Category": cat}
            for t in tissues:
                rec[t] = round(float(rng.normal(0, 2.5)), 4)
            rows.append(rec)
        return pd.DataFrame(rows)

    gene = "Rnf212" if "rnf212" in example_id else "Mlh3"
    chrom = "chr5" if gene == "Rnf212" else "chr12"
    rows = []
    for i in range(1, 6):
        rec = {
            "Gene": gene, "SNP_ID": f"rs23582495{i}", "Chromosome": chrom,
            "Position": 85234000 + i * 500, "Strain": "SPRET/EiJ",
            "Ref": "A", "Alt": "G", "Category": "Intron"
        }
        for t in ["testis_Histone_ChIP-seq_scorer", "liver_DNase-seq_scorer", "brain_RNA-seq_scorer", "pancreas_ATAC-seq_scorer"]:
            rec[t] = round(float(rng.normal(0, 10.0)), 4)
        rows.append(rec)
    return pd.DataFrame(rows)


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


@app.get("/api/example/{example_id}")
def load_example(
    example_id: str,
    tissues: str = Query(default="liver,testis"),
    assay: str = Query(default="ALL"),
    max_tracks: int = Query(default=40),
):
    if example_id in AG2_FILES:
        file_path = find_file(AG2_FILES[example_id])
        if not file_path:
            return JSONResponse(
                status_code=404,
                content={"detail": f"{AG2_FILES[example_id]} not found in examples\\ or C:\\Users\\granc\\"},
            )

        all_cols = list(pd.read_csv(file_path, nrows=0).columns)
        meta_present = [c for c in all_cols if c in META_COLS]
        track_pool = [c for c in all_cols if c not in META_COLS]

        chosen_organs = [t.strip().lower() for t in tissues.split(",") if t.strip()]
        keywords = [kw for org in chosen_organs for kw in TISSUE_SYNONYMS.get(org, [org])]
        matched = [c for c in track_pool if any(kw in c.lower() for kw in keywords)] if keywords else track_pool

        if assay != "ALL":
            matched = [c for c in matched if assay.lower() in c.lower()]

        selected = matched[:max_tracks] if matched else track_pool[:max_tracks]
        df = pd.read_csv(file_path, usecols=meta_present + selected)
        return JSONResponse(serialize_dataframe(df, total_available=len(matched)))

    local_override = find_file(f"{example_id}.csv")
    if local_override:
        df = pd.read_csv(local_override)
        return JSONResponse(serialize_dataframe(df))

    return JSONResponse(serialize_dataframe(get_builtin_fallback(example_id)))


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()
    name = file.filename.lower()
    if name.endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(content))
    else:
        sep = "\t" if name.endswith(".tsv") else ","
        df = pd.read_csv(io.BytesIO(content), sep=sep, compression="infer")
    return JSONResponse(serialize_dataframe(df))


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8001, reload=True)