import pandas as pd
from typing import List, Tuple
import concurrent.futures

from core._3_2_split_meaning import split_sentence
from core.prompts import get_align_prompt
from rich.panel import Panel
from rich.console import Console
from rich.table import Table
from core.utils import *
from core.utils.models import *
console = Console()

# ! You can modify your own weights here
# Chinese and Japanese 2.5 characters, Korean 2 characters, Thai 1.5 characters, full-width symbols 2 characters, other English-based and half-width symbols 1 character
def calc_len(text: str) -> float:
    text = str(text) # force convert
    def char_weight(char):
        code = ord(char)
        if 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF:  # Chinese and Japanese
            return 1.75
        elif 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF:  # Korean
            return 1.5
        elif 0x0E00 <= code <= 0x0E7F:  # Thai
            return 1
        elif 0xFF01 <= code <= 0xFF5E:  # full-width symbols
            return 1.75
        else:  # other characters (e.g. English and half-width symbols)
            return 1

    return sum(char_weight(char) for char in text)

def align_subs(src_sub: str, tr_sub: str, src_part: str) -> Tuple[List[str], List[str], str]:
    align_prompt = get_align_prompt(src_sub, tr_sub, src_part)
    src_parts = src_part.split('\n')

    def valid_align(response_data):
        if not isinstance(response_data, dict) or 'align' not in response_data:
            return {"status": "error", "message": "Missing required key: `align`"}
        align_list = response_data['align']
        if not isinstance(align_list, list) or len(align_list) != len(src_parts):
            return {"status": "error", "message": f"Align length mismatch: expected {len(src_parts)}, got {len(align_list) if isinstance(align_list, list) else type(align_list).__name__}"}
        for idx, item in enumerate(align_list):
            key = f'target_part_{idx+1}'
            if not isinstance(item, dict) or key not in item or item[key] is None:
                return {"status": "error", "message": f"Missing required key `{key}` in align item {idx}"}
        return {"status": "success", "message": "Align completed"}
    parsed = ask_gpt(align_prompt, resp_type='json', valid_def=valid_align, log_title='align_subs')
    align_data = parsed['align']
    tr_parts = [str(item[f'target_part_{i+1}']).strip() for i, item in enumerate(align_data)]
    
    whisper_language = load_key("whisper.language")
    language = load_key("whisper.detected_language") if whisper_language == 'auto' else whisper_language
    joiner = get_joiner(language)
    tr_remerged = joiner.join(tr_parts)
    
    table = Table(title="🔗 Aligned parts")
    table.add_column("Language", style="cyan")
    table.add_column("Parts", style="magenta")
    table.add_row("SRC_LANG", "\n".join(src_parts))
    table.add_row("TARGET_LANG", "\n".join(tr_parts))
    console.print(table)
    
    return src_parts, tr_parts, tr_remerged

def split_align_subs(src_lines: List[str], tr_lines: List[str], speaker_lines: List = None):
    """🎙️ multi-speaker support (see plan_multispeaker):
    `speaker_lines` is an optional parallel list aligned with src_lines. When a line is
    split into N parts, every part inherits the original line's speaker_id.
    Returns (src, tr, remerged) when speaker_lines is None, else (src, tr, remerged, spk).
    """
    subtitle_set = load_key("subtitle")
    MAX_SUB_LENGTH = subtitle_set["max_length"]
    TARGET_SUB_MULTIPLIER = subtitle_set["target_multiplier"]
    remerged_tr_lines = tr_lines.copy()
    spk_lines = list(speaker_lines) if speaker_lines is not None else None
    
    to_split = []
    for i, (src, tr) in enumerate(zip(src_lines, tr_lines)):
        src, tr = str(src), str(tr)
        if len(src) > MAX_SUB_LENGTH or calc_len(tr) * TARGET_SUB_MULTIPLIER > MAX_SUB_LENGTH:
            to_split.append(i)
            table = Table(title=f"📏 Line {i} needs to be split")
            table.add_column("Type", style="cyan")
            table.add_column("Content", style="magenta")
            table.add_row("Source Line", src)
            table.add_row("Target Line", tr)
            console.print(table)
    
    @except_handler("Error in split_align_subs")
    def process(i):
        split_src = split_sentence(src_lines[i], num_parts=2).strip()
        src_parts, tr_parts, tr_remerged = align_subs(src_lines[i], tr_lines[i], split_src)
        src_lines[i] = src_parts
        tr_lines[i] = tr_parts
        remerged_tr_lines[i] = tr_remerged
        if spk_lines is not None:
            # propagate parent's speaker_id to every split part
            spk_lines[i] = [spk_lines[i]] * len(src_parts)
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=load_positive_int("api.max_workers", fallback_key="max_workers", default=1)) as executor:
        list(executor.map(process, to_split))
    
    # Flatten `src_lines` and `tr_lines`
    src_lines = [item for sublist in src_lines for item in (sublist if isinstance(sublist, list) else [sublist])]
    tr_lines = [item for sublist in tr_lines for item in (sublist if isinstance(sublist, list) else [sublist])]
    
    if spk_lines is None:
        return src_lines, tr_lines, remerged_tr_lines
    spk_lines = [item for sublist in spk_lines for item in (sublist if isinstance(sublist, list) else [sublist])]
    return src_lines, tr_lines, remerged_tr_lines, spk_lines

def split_for_sub_main():
    console.print("[bold green]🚀 Start splitting subtitles...[/bold green]")
    
    df = pd.read_excel(_4_2_TRANSLATION)
    src = df['Source'].tolist()
    trans = df['Translation'].tolist()
    # 🎙️ multi-speaker support (see plan_multispeaker): keep speaker_id in lockstep
    has_speakers = 'speaker_id' in df.columns
    spk = df['speaker_id'].tolist() if has_speakers else None
    split_spk = spk  # default for "break on attempt 1" path
    
    subtitle_set = load_key("subtitle")
    MAX_SUB_LENGTH = subtitle_set["max_length"]
    TARGET_SUB_MULTIPLIER = subtitle_set["target_multiplier"]
    
    for attempt in range(3):  # 多次切割
        console.print(Panel(f"🔄 Split attempt {attempt + 1}", expand=False))
        if has_speakers:
            split_src, split_trans, remerged, split_spk = split_align_subs(src.copy(), trans.copy(), spk)
        else:
            split_src, split_trans, remerged = split_align_subs(src.copy(), trans.copy())
        
        # 检查是否所有字幕都符合长度要求
        if all(len(s) <= MAX_SUB_LENGTH for s in split_src) and \
           all(calc_len(tr) * TARGET_SUB_MULTIPLIER <= MAX_SUB_LENGTH for tr in split_trans):
            break
        
        # 更新源数据继续下一轮分割
        src, trans = split_src, split_trans
        if has_speakers:
            spk = split_spk

    # 确保二者有相同的长度，防止报错
    if len(src) > len(remerged):
        remerged += [None] * (len(src) - len(remerged))
    elif len(remerged) > len(src):
        pad_n = len(remerged) - len(src)
        src += [None] * pad_n
        if has_speakers:
            spk += [None] * pad_n
    
    df_split = pd.DataFrame({'Source': split_src, 'Translation': split_trans})
    df_remerged = pd.DataFrame({'Source': src, 'Translation': remerged})
    if has_speakers:
        df_split['speaker_id'] = split_spk
        df_remerged['speaker_id'] = spk
    df_split.to_excel(_5_SPLIT_SUB, index=False)
    df_remerged.to_excel(_5_REMERGED, index=False)

if __name__ == '__main__':
    split_for_sub_main()
