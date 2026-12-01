"""Render the version catalog from checked-in, evidence-linked registry data."""
import argparse,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CATALOG=ROOT/'reports/experiments/registry.json'
TARGET=ROOT/'docs/EXPERIMENT_INDEX.md'
CATEGORIES={'historical':'Lịch sử','alternative':'Hướng thay thế','research_lab':'Tabular lab',
    'public_reproduction':'Tái tạo public','own_postprocess':'Own postprocess','own_training':'Train mới'}
STATES={'historical_output':'Có output lịch sử','unknown_output':'Chưa xác nhận output','observed_complete':'COMPLETE đã quan sát',
    'archived_implementation':'Code đã archive','smoke_and_pilots':'Smoke/pilot','smoke_and_resume':'Smoke/resume',
    'observed_failed':'Run bị lỗi','current_validated_pending_full':'Đã kiểm vận hành; chờ FULL',
    'pending_full_results':'Chờ kết quả FULL/public','historical_analysis':'Phân tích lịch sử',
    'raw_prediction_rerun_observed':'Report có rerun raw predictions'}


def cell(value):return str(value).replace('|',r'\|').replace('\n',' ')
def anchor(key):return key.replace('.','-')


def render(data):
    lines=['# Các version và hướng thí nghiệm','',
        '> Sinh từ [registry.json](../reports/experiments/registry.json); cập nhật registry rồi chạy `python scripts/build_experiment_index.py --write`.','',
        f'Bản hiện hành: **{data["active_version"]}**. Ngày tổng hợp bằng chứng: **{data["reviewed_as_of"]}**. '
        'Đây là ngày rà tài liệu, không phải khẳng định mọi run đã được chạy lại hôm đó.','',
        'Tên version trong repo độc lập với Kaggle “Mullet Ver…” và tên ZIP tải về. Không tự gán một bản V9 chưa có source riêng. '
        'Public từ ảnh người dùng được ghi rõ; HPO/SELECT/AUDIT không phải public. V7 đã gỡ vì là kết quả của bên khác, chỉ giữ provenance lịch sử.','',
        '**Cập nhật 01/12/2026:** [báo cáo public/private](OUTPUT_RESULTS.md) và [snapshot 42 submission](../reports/leaderboard/2026-12-01/submissions.json) bổ sung điểm private. '
        'Bảng metric từng version dưới đây giữ provenance cũ; điểm theo tên file chưa có hash/config không tự xác nhận exact release.','',
        '[Chạy bản hiện tại](RUN_CURRENT.md) · [Kết quả và archive](OUTPUT_RESULTS.md) · [Thí nghiệm tiếp theo](../planning/EXPERIMENT_BACKLOG.md)','',
        '| Bản | Nhánh | Bằng chứng vận hành | Notebook/source |','|---|---|---|---|']
    for v in data['versions']:
        source=f'[notebook](../{v["notebook"]})' if v['notebook'] else f'[git {v["source_ref"][:7]}](https://github.com/kmt74/predicting-credit-card-fraud/blob/{v["source_ref"]}/notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb)'
        lines.append(f'| [{cell(v["title"])}](#{anchor(v["id"])}) | {cell(CATEGORIES.get(v["category"],v["category"]))} | {cell(STATES.get(v["status"],v["status"]))} | {source} |')
    lines+=['','`observed_complete` là có output cho đúng phạm vi run; V8 COMPLETE không có nghĩa đã train base models mới. '
        '`smoke_and_resume`/`smoke_and_pilots` chỉ là bằng chứng local; bản current vẫn đang chờ full output/public sau fix.','']
    for v in data['versions']:
        lines += [f'<a id="{anchor(v["id"])}"></a>','',f'## {v["title"]}','',
            '**Dữ liệu:** '+ '; '.join(v['inputs'])+'.','',
            '**Feature/xử lý:** '+ '; '.join(v['features'])+'.','',
            '**Model:** '+ '; '.join(v['models'])+'.','',
            '**Ensemble/validation:** '+ '; '.join(v['ensemble'])+'.','',
            '**Kết quả:** '+v['result'],'',
            '**Giới hạn:** '+' '.join(v['limitations']),'']
        if v['uses_public_predictions']:lines+=['**Lineage:** dùng prediction cộng đồng; upstream có LM/public-board-fitted signals. Không phải own training score.','']
        if v['uses_language_tokenizer']:lines+=['**Lịch sử:** có language tokenizer; current V10 không dùng tokenizer/LLM này.','']
        if v['uses_pretrained_tabular']:lines+=['**Weights:** pretrained tabular branch riêng; current V10 train từ đầu, không cần các weights này.','']
        if v['metrics']:
            lines+=['| Phạm vi | Phương án | ROC-AUC | Nguồn |','|---|---|---:|---|']
            for m in v['metrics']:
                label=m['scope']+(' (ảnh)' if m['provenance_kind']=='user_screenshot' else '')
                score=f'{m["value"]:.5f}' if m['scope']=='public' else f'{m["value"]:.8f}'
                lines.append(f'| {label} | {cell(m["variant"])} | {score} | [evidence](../{m["source"]["path"]}) |')
            lines.append('')
        else:lines+=['**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.','']
        lines+=['**Đọc tiếp:** '+ ' · '.join(f'[{p}](../{p})' for p in v['evidence']), '']
    return '\n'.join(lines).rstrip()+'\n'


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--write',action='store_true');g.add_argument('--check',action='store_true');args=p.parse_args()
    expected=render(json.loads(CATALOG.read_text(encoding='utf-8')))
    if args.write:TARGET.write_text(expected,encoding='utf-8',newline='\n');print('Wrote docs/EXPERIMENT_INDEX.md')
    else:
        assert TARGET.read_text(encoding='utf-8')==expected,'Experiment index stale: run python scripts/build_experiment_index.py --write'
        print('PASS: experiment index matches registry')


if __name__=='__main__':main()
