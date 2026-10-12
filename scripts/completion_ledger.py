"""Additive homogeneous completion ledger; legacy research inventory is unchanged."""
from ptdialect.completion_ledger import generate
import argparse

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/completion-ledger-profiles.v1.json')
    parser.add_argument('--output',default='results/completion-ledger')
    parser.add_argument('--final-records-authorized',action='store_true')
    args=parser.parse_args()
    generate(args.config,args.output,final_records_authorized=args.final_records_authorized)
