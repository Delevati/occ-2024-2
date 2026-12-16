#!/usr/bin/env python3
"""Empacota evidencias da defesa sem executar experimentos nem abrir rasters.
Python 3.10+, somente biblioteca padrao. Preserva os arquivos originais byte a byte.
"""
import argparse
import csv
import io
import json
import os
import zipfile
from pathlib import Path
from datetime import datetime
from collections import Counter

REGIOES = ('AL', 'BA', 'MG-SP-RJ', 'MT', 'PI-PE-CE', 'RS')
EXP = 'heuristic_sensitivity_v214'
VERSOES = ('cplex_monte_carlo', 'cplex_gamma_sensitivity', '1cplex_monte_carlo1', '2cplex_monte_carlo', 'cloud_mask_audit')
EXT_META = {'.csv', '.json', '.txt', '.log', '.jsonl', '.geojson'}
ROOT_CSV = ('batch_summary.csv', 'mosaic_pair_overlap_repair_summary.csv')
BASE_FILES = ('preprocessed_catalog.json', 'base_manifest.json', 'overlap_cache.json')

def walk_meta(path):
    # Nao segue links de diretorios e nao abre arquivos raster/ZIP.
    if not path.is_dir() or path.is_symlink():
        return
    for folder, dirs, names in os.walk(path, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(folder)/d).is_symlink())
        for name in sorted(names):
            p = Path(folder)/name
            if not p.is_symlink() and p.suffix.lower() in EXT_META:
                yield p

def read_json(p):
    with p.open(encoding='utf-8-sig') as f:
        return json.load(f)

def csv_bytes(rows, fields):
    f = io.StringIO(newline='')
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader(); w.writerows(rows)
    return f.getvalue().encode('utf-8-sig')

class Exportador:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.inventory = {}; self.errors = []; self.scenarios = []
        self.first = set(); self.detail = {r:set() for r in REGIOES}
        self.coverage = []
    def note(self, p, category, first=False, region=None):
        if not p.is_file() or p.is_symlink(): return False
        try:
            rel = p.relative_to(self.root).as_posix()
            self.inventory[rel] = {'path':rel,'category':category,'bytes':p.stat().st_size}
            if first: self.first.add(p)
            if region: self.detail[region].add(p)
            return True
        except OSError as exc:
            self.errors.append({'path':str(p),'error':str(exc)});return False
    def collect(self):
        for name in ROOT_CSV:
            self.note(self.root/name,'auxiliar',True)
        for r in REGIOES:
            print('Inventariando',r,flush=True)
            exp = self.root/r/EXP
            self.note(exp/'scenario_index.json','indice',True,r)
            for n in BASE_FILES:
                self.note(exp/'base'/n,'base',n!='overlap_cache.json',r)
            for sub in (exp/'summaries', self.root/r/'reports'):
                for p in walk_meta(sub):
                    self.note(p,'resumo_regional' if sub.name=='summaries' else 'download_report',True,r)
            count=Counter(); samples={}
            for p in walk_meta(exp/'scenarios'):
                if p.name!='scenario.json': continue
                self.note(p,'manifesto_cenario',True,r)
                try:
                    sc=read_json(p)
                    sid=str(sc.get('scenario_id',p.parent.name));kind=str(sc.get('kind','desconhecido'))
                    count[kind]+=1
                    files=[p.parent/n for n in ('all_processed_images_log.json','optimization_parameters.json',f'optimization_parameters-{r}-precalc.json')]
                    exists=[self.note(q,'dados_heuristica',kind!='monte_carlo_uniform',r) for q in files]
                    # Amostra de cada combinacao atributo/amplitude. Prioriza menor repeticao.
                    if kind=='monte_carlo_uniform':
                        key=(str(sc.get('attribute')),str(sc.get('amplitude_pp')))
                        try: rep=int(sc.get('rep'))
                        except (ValueError,TypeError): rep=10**9
                        if key not in samples or rep<samples[key][0]: samples[key]=(rep,files)
                    result=self.root/'cplex_monte_carlo'/'results'/r/sid/'cplex_result.json'
                    has_solver=self.note(result,'cplex_atual',True,r) if kind=='monte_carlo_uniform' else False
                    self.scenarios.append(dict(region=r,scenario_id=sid,kind=kind,attribute=sc.get('attribute'),amplitude_pp=sc.get('amplitude_pp'),rep=sc.get('rep'),seed=sc.get('seed'),central_threshold=sc.get('central_threshold'),manifest=p.relative_to(self.root).as_posix(),log=exists[0],raw=exists[1],precalc=exists[2],cplex=has_solver))
                except Exception as exc: self.errors.append({'path':str(p),'error':str(exc)})
            for _,files in samples.values():
                for p in files:
                    if p.is_file() and not p.is_symlink():self.first.add(p)
            self.coverage.append({'region':r,'experiment_exists':exp.is_dir(),'scenario_counts':dict(count),'base_files':{n:(exp/'base'/n).is_file() for n in BASE_FILES}})
        # Atual e gamma: originais de todas as solucoes, inclusive orfaos, mantidos separados.
        # Versoes antigas: apenas inventario e resumos CSV/JSON da raiz, nunca misturados.
        for folder in VERSOES:
            print('Inventariando',folder,flush=True)
            root=self.root/folder
            for p in walk_meta(root):
                rel=p.relative_to(root)
                if folder=='cloud_mask_audit':
                    # Auditoria potencialmente volumosa: apenas inventario; pequenos resumos.
                    include = p.suffix.lower()=='.csv' and p.stat().st_size<=5*1024*1024 and ('summary' in p.name.lower() or len(rel.parts)==1)
                    self.note(p,'auditoria_mascara',include)
                elif folder in ('cplex_monte_carlo','cplex_gamma_sensitivity'):
                    include = p.name=='cplex_result.json' or len(rel.parts)==1
                    self.note(p,folder,include)
                else:
                    self.note(p,'historico_'+folder,len(rel.parts)==1 and p.suffix.lower() in {'.csv','.json'} and p.stat().st_size<=10*1024*1024)
    def make_zip(self,name,files,extra=None):
        dest=self.out/name
        with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for p in sorted(files):
                try:
                    if p.is_symlink(): raise ValueError('Link simbolico ignorado')
                    z.write(p,'originais/'+p.relative_to(self.root).as_posix())
                except Exception as exc: self.errors.append({'path':str(p),'error':str(exc)})
            for k,v in (extra or {}).items():z.writestr(k,v)
        print(f'{dest.name}: {dest.stat().st_size/1024**2:.2f} MiB',flush=True)
        return dest
    def run(self, detailed):
        self.collect()
        self.out.mkdir(parents=True,exist_ok=False)
        for r in detailed:
            self.make_zip(f'02_DETALHADO_{r}.zip',self.detail[r])
        rows=[]
        for rel,v in sorted(self.inventory.items()):
            rows.append({**v,'in_summary':self.root/rel in self.first,'in_detail_regions':';'.join(r for r in detailed if self.root/rel in self.detail[r])})
        extra={
            'inventario.csv':csv_bytes(rows,['path','category','bytes','in_summary','in_detail_regions']),
            'cenarios.csv':csv_bytes(self.scenarios,['region','scenario_id','kind','attribute','amplitude_pp','rep','seed','central_threshold','manifest','log','raw','precalc','cplex']),
            'cobertura.json':json.dumps(self.coverage,ensure_ascii=False,indent=2),
            'LEIA-ME.txt':('01_RESUMO: catalogos pre-heuristica, manifestos, resumos, solucoes CPLEX, cenarios deterministas completos e uma repeticao por atributo/amplitude/regiao.\n02_DETALHADO: todos os JSON conhecidos da heuristica, cache de sobreposicoes e resultados CPLEX correspondentes, por regiao.\nArquivos originais preservados. Versoes antigas do CPLEX separadas, apenas resumos da raiz.\nNenhum raster, ZIP Sentinel, jogo ou documento pessoal e aberto ou copiado.\nO inventario descreve arquivos encontrados; nao valida otimalidade nem confirma a versao usada na dissertacao.\n')
        }
        self.make_zip('01_RESUMO.zip',self.first,extra)
        (self.out/'ERROS.json').write_text(json.dumps(self.errors,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Cenarios encontrados:',len(self.scenarios),'| avisos/erros:',len(self.errors))
        print('Saida:',self.out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(r'F:\Downloads'))
    p.add_argument('--out',type=Path)
    p.add_argument('--detalhado',nargs='*',choices=REGIOES,default=None,help='Sem regioes: gera um ZIP detalhado para cada uma das seis regioes; com regioes: apenas as indicadas.')
    a=p.parse_args();root=a.root.resolve()
    if not root.is_dir():p.error(f'Raiz inexistente: {root}')
    if not any((root/r/EXP).is_dir() for r in REGIOES):p.error('Nenhum experimento regional encontrado.')
    out=(a.out or root/('DEFESA_ENVIO_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists():p.error(f'Saida ja existe: {out}')
    if out==root or any(out.is_relative_to(root/r) for r in (*REGIOES,*VERSOES)):p.error('Saida deve ficar fora das pastas de resultados.')
    detailed=() if a.detalhado is None else (a.detalhado or REGIOES)
    Exportador(root,out).run(detailed)
if __name__=='__main__': main()
