"""Rerun completed stages from their checkpoints, requiring byte-identical economic outputs."""
import argparse
from stage4_books import ROOT,BASE,ALT,brc_replay,file_hash,read,write


def run(root,stage):
    if stage=="brc":
        files=["brc_"+n+".parquet" for n in ("daily","positions","issues","payments")]
        def replay(): brc_replay(root,2)
    elif stage=="accrual":
        from stage4_accrual import run as replay_accrual
        files=["accrual_"+n+".parquet" for n in ("daily","by_name","allocations","cash_journal","issues","payments","marks","events")]
        def replay(): replay_accrual(root,2)
    else:
        from stage4_recovery import run as recover
        from stage4_indices import run as indices
        files=["daily_indices.csv","all_three_daily.csv","brc_recovery.parquet","accrual_recovery.parquet","brc_position_values.parquet","accrual_unit_values.parquet","ledger_audit.json"]
        def replay():
            for product in ("brc","accrual"):
                recover(root,product,2)
            indices(root)
    def digest(): return {n:file_hash(root/n) for n in files}
    before=digest()
    receipt=root/(stage+"_receipt.json")
    first_receipt=read(receipt) if receipt.exists() else None
    if stage=="accrual":
        initial=root/"accrual_initial_receipt.json"
        if not initial.exists():
            write(initial,first_receipt)
        first_receipt=read(initial)
    replay()
    after=digest()
    if before!=after: raise ValueError("Resume checksum difference: "+str([n for n in files if before[n]!=after[n]]))
    write(root/("resume_"+stage+".json"),dict(stage=stage,matched=len(files),before=before,after=after,
                                               initial_receipt=first_receipt,resumed_receipt=read(receipt) if receipt.exists() else None))
    print(root.name,stage,len(files),"byte-identical outputs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("leg",choices=[BASE.name,ALT.name]);p.add_argument("stage",choices=["brc","accrual","indices"])
    a=p.parse_args();run(ROOT/a.leg,a.stage)
