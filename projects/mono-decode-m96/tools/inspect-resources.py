#!/usr/bin/env python3
"""CPU layout model of frozen gfx942/TP4 target source; not compiler resource metadata."""
import argparse
import json


def align16(n):
    return (n+15)//16*16


def layout(m):
    picks=6*m; union=min(picks,384); tiles=min(picks,union+picks//6)
    compact=m>80
    order=2*picks+1+union if compact else 3*picks+1+union+384
    first=order+(picks+1)//2 if compact else order+picks
    mask=first+union+1
    queue=first+(union+2)//2 if compact else mask+(0 if m>48 else max(2,(m+31)//32)*384)
    tile_first=queue+1
    tile_slot=tile_first+(union+2)//2 if compact else tile_first+union+1
    tab_words=tile_slot+(tiles+1)//2 if compact else tile_slot+tiles
    rows=min(m,6)
    # lds_row(words) adds four words, and lds_tail(576) adds twelve words.
    x_tile_words=rows*((5120//4+4)+(5120//32+4))
    shared_tile_words=rows*(576//4+4)+12+rows*(576//32+4)
    contribution_words=2*picks*8
    sdl_words=2*m*16//(2 if m>48 else 1)
    stage_words=max(x_tile_words,shared_tile_words+contribution_words+sdl_words)
    members=[('red',8192 if m>64 else 16384),('tab',tab_words*4),('pair',rows*16*4),
             ('stage',stage_words*4),('tls',8)]
    cursor=0; offsets=[]
    for name,size in members:
        start=align16(cursor); offsets.append({'name':name,'offset_bytes':start,'size_bytes':size});cursor=start+size
    moe=align16(cursor)
    seam=16384+12288+(256 if m>48 else 512)*m+128*m
    k1_seam=seam-128*m
    blocks=304 if m>80 else 256
    return {'M':m,'source_admits_M':1<=m<=96,'model_only':True,'blocks_K1':256,'blocks_K2':blocks,
            'shared_units':36*((m+5)//6),'two_shared_pass_capacity':2*blocks,
            'K1_placement_lhs':160+2*m,'K1_placement_rhs':352,
            'K2_placement_lhs':160+2*m,'K2_placement_rhs':blocks+64,
            'K1_seam_bytes':k1_seam,'K2_seam_bytes':seam,'MoE_bytes':moe,
            'union_seam_MoE_max_bytes':max(seam,moe),'LDS_budget_bytes':65536,
            'MoE_members':offsets,'stage_live_max_bytes':stage_words*4,
            'note':'K1 front and K2 attention union members, register pressure and compiler padding need separate compiled checks; M>96 is extrapolation only.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows',default='42,64,80,81,84,96,97')
    args=parser.parse_args()
    values=[int(x) for x in args.rows.split(',')]
    if not all(6<m<=128 for m in values):parser.error('This explanatory layout model covers M7..128 only')
    print(json.dumps([layout(m) for m in values],indent=2))
