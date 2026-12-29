"""Optional reconstruction from an authorized local raw prefix and frozen metadata.

Uses the saved training-only DC estimate and original calibration rule; never
downloads data or overwrites canonical arrays. Not needed for paper generation.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from project_common import ROOT, read_json, dump, require
from uclada.signal_processing import subband_power,fit_occupancy,chronological_split


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--day',default='Day1')
    args=parser.parse_args()
    record=next(r for r in read_json(ROOT/'data/cohort.json')['records'] if r['day']==args.day)
    canonical=ROOT/'data/processed'/Path(record['trace_path']).name
    meta=read_json(canonical.with_suffix('.metadata.json'))
    count=meta['source_prefix_bytes']; require(args.raw.stat().st_size>=count,'Raw prefix too short')
    digest=hashlib.sha256()
    with args.raw.open('rb') as stream:
        remaining=count
        while remaining:
            block=stream.read(min(1024*1024,remaining)); digest.update(block); remaining-=len(block)
    require(digest.hexdigest()==meta['source_prefix_sha256'],'Raw prefix source hash differs')
    raw=np.memmap(args.raw,mode='r',dtype='<c8')
    start=meta['discard_samples']; length=meta['slots']*meta['fft_size']
    samples=np.asarray(raw[start:start+length])
    require(np.isfinite(samples).all(),'Nonfinite retained IQ')
    dc=complex(*meta['dc_correction']['complex_train_mean'])
    corrected=samples-dc
    offsets=np.array(meta['freq_centers_hz'])-meta['recording']['Center_Frequency_MHz']*1e6
    powers=subband_power(corrected,meta['sample_rate_hz'],meta['fft_size'],offsets,meta['bandwidth_hz'])
    db=10*np.log10(np.maximum(powers,1e-30))
    splits=chronological_split(len(db),embargo=20)
    occupancy,calibration=fit_occupancy(db,splits['train'],6,'global_lower_quantile')
    with np.load(canonical,allow_pickle=False) as data:
        require(np.array_equal(occupancy,data['occupancy']),'Reprocessed activity differs; canonical data remain intact')
    output=ROOT/'reproductions/preprocessed'; output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/canonical.name,occupancy=occupancy,**splits)
    dump(output/f'{args.day}_receipt.json',{'status':'ACTIVITY_MATCH','source_hash_verified':True,
          'dc_estimate':'frozen original first-4000-window estimate','calibration':calibration,
          'canonical_overwritten':False,'performance_trials_executed':0})
    print('ACTIVITY_MATCH; output written under reproductions/preprocessed')


if __name__=='__main__':main()
