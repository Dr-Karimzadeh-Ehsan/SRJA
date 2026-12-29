"""Prepare and verify the English writing kit and complete GitHub repository ZIP."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile,ZIP_DEFLATED
from project_common import ROOT,dump,read_json,require,sha

IGNORED_DIRS={'__pycache__','.git','.venv','.pytest_cache','.ruff_cache','deliverables','reproductions','build','dist'}
IGNORED_FILES={'MANIFEST.json','provenance/verification.json','provenance/package_report.json'}


def files(root):
    for path in sorted(root.rglob('*')):
        relative=path.relative_to(root)
        if not path.is_file() or any(p in IGNORED_DIRS or p.endswith('.egg-info') for p in relative.parts): continue
        if relative.as_posix() in IGNORED_FILES or path.suffix in {'.pyc','.aux','.log','.out','.toc'}: continue
        yield path


def manifest(root):
    value={p.relative_to(root).as_posix():sha(p) for p in files(root)}
    dump(root/'MANIFEST.json',value)
    return value


def copy_package(destination,kind):
    destination.mkdir(parents=True)
    for path in files(ROOT):
        relative=path.relative_to(ROOT)
        if kind=='writing' and (relative.parts[:2] in [('results','runs'),('data','processed')]): continue
        target=destination/relative; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    package=read_json(destination/'PACKAGE.json'); package['kind']=kind
    if kind=='writing':
        package['raw_evidence_included']=False
        (destination/'README.md').write_text('''# SRJA English paper-writing package

The complete English article is under `manuscript/` in PDF, Word, LaTeX, and Markdown. Seven editable publication tables, six figures in PNG/PDF/SVG, all plot data, all 17 scientific CSV tables, bibliography, writing instructions, and rebuild scripts are included.

Install Python dependencies with `python -m pip install -e '.[study,publishing]'`. Pandoc and XeLaTeX are needed to build publication formats.

```sh
python project.py test
python project.py verify
python project.py tables
python project.py figures
python project.py paper
```

These commands use cached final numeric records. This compact package omits bulk event logs and processed RF arrays; full input/event replay and fresh method reproduction require the accompanying complete GitHub package. No archived comparator is rerun. Read `docs/WRITING_GUIDE.md` before editing and `docs/RESULTS.md` for the supported claim scope.
''')
    dump(destination/'PACKAGE.json',package)
    manifest(destination)


def run(root,*arguments):
    result=subprocess.run([sys.executable,str(root/'project.py'),*arguments],cwd=root,text=True,capture_output=True)
    require(result.returncode==0,result.stdout+'\n'+result.stderr)
    return result.stdout[-2500:]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Prove compact-kit rebuild in isolation without writing ZIPs')
    args=parser.parse_args()
    if args.check_only:
        with tempfile.TemporaryDirectory(prefix='srja-writing-build-') as temp:
            root=Path(temp)/'SRJA_PAPER_WRITING_PACKAGE_EN';copy_package(root,'writing')
            tests=run(root,'test'); statistics=run(root,'tables')
            run(root,'figures'); run(root,'paper')
            manifest(root); verification=run(root,'verify')
            report={'status':'PASS','isolated_writing_kit_rebuilt':True,'tests':tests,
                    'statistics':statistics,'verification':verification,'new_performance_trials':0,
                    'comparator_trials':0,'old_project_dependencies':False}
            dump(ROOT/'provenance/portable_build_check.json',report)
            print(json.dumps({'status':'PASS','isolated_writing_kit_rebuilt':True,'rf_trials':0}))
        return
    manifest(ROOT)
    out=ROOT/'deliverables';out.mkdir(exist_ok=True)
    reports=[]
    for kind,name in [('writing','SRJA_PAPER_WRITING_PACKAGE_EN'),('complete','SRJA_GITHUB_FINAL_CODE_AND_RESULTS')]:
        with tempfile.TemporaryDirectory(prefix='srja-package-') as temp:
            temp=Path(temp); source=temp/name; copy_package(source,kind)
            archive=out/f'{name}.zip'
            with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as target:
                for path in sorted(source.rglob('*')):
                    if path.is_file():target.write(path,Path(name)/path.relative_to(source))
            extracted=temp/'extracted'
            with ZipFile(archive) as target:
                require(target.testzip() is None,'ZIP CRC verification failed')
                target.extractall(extracted)
            extracted=extracted/name
            require(manifest(source)==read_json(extracted/'MANIFEST.json'),'Extracted manifest differs')
            tests=run(extracted,'test'); verification=run(extracted,'verify')
            reports.append({'package':archive.name,'kind':kind,'bytes':archive.stat().st_size,
                            'sha256':sha(archive),'files':len(read_json(extracted/'MANIFEST.json')),
                            'tests':'PASS','verification':verification})
    dump(ROOT/'provenance/package_report.json',{'status':'PASS','packages':reports,
          'new_performance_trials':0,'comparator_trials':0})
    print(json.dumps({'status':'PASS','packages':[{k:v for k,v in r.items() if k!='verification'} for r in reports]}))


if __name__=='__main__':main()
