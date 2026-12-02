import pandas as pd
import json
import concurrent.futures
from core.translate_lines import translate_lines
from core._4_1_summarize import search_things_to_note_in_prompt
from core._8_1_audio_task import check_len_then_trim
from core._6_gen_sub import align_timestamp
from core.utils import *
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from difflib import SequenceMatcher
from core.utils.models import *
console = Console()

# Function to split text into chunks
def split_chunks_by_chars(chunk_size, max_i): 
    """Split text into chunks based on character count, return a list of multi-line text chunks"""
    with open(_3_2_SPLIT_BY_MEANING, "r", encoding="utf-8") as file:
        sentences = file.read().strip().split('\n')

    chunks = []
    chunk = ''
    sentence_count = 0
    for sentence in sentences:
        if chunk and (len(chunk) + len(sentence + '\n') > chunk_size or sentence_count == max_i):
            chunks.append(chunk.strip())
            chunk = sentence + '\n'
            sentence_count = 1
        else:
            chunk += sentence + '\n'
            sentence_count += 1
    if chunk.strip():
        chunks.append(chunk.strip())
    return chunks

# Get context from surrounding chunks
def get_previous_content(chunks, chunk_index):
    return None if chunk_index == 0 else chunks[chunk_index - 1].split('\n')[-3:] # Get last 3 lines
def get_after_content(chunks, chunk_index):
    return None if chunk_index == len(chunks) - 1 else chunks[chunk_index + 1].split('\n')[:2] # Get first 2 lines

# 🔍 Translate a single chunk
def translate_chunk(chunk, chunks, theme_prompt, i):
    things_to_note_prompt = search_things_to_note_in_prompt(chunk)
    previous_content_prompt = get_previous_content(chunks, i)
    after_content_prompt = get_after_content(chunks, i)
    translation, english_result = translate_lines(chunk, previous_content_prompt, after_content_prompt, things_to_note_prompt, theme_prompt, i)
    return i, english_result, translation

# Add similarity calculation function
def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()

# 🚀 Main function to translate all chunks
@check_file_exists(_4_2_TRANSLATION)
def translate_all():
    console.print("[bold green]Start Translating All...[/bold green]")
    chunks = split_chunks_by_chars(chunk_size=600, max_i=10)
    with open(_4_1_TERMINOLOGY, 'r', encoding='utf-8') as file:
        theme_prompt = json.load(file).get('theme')

    # 🔄 Use concurrent execution for translation
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        task = progress.add_task("[cyan]Translating chunks...", total=len(chunks))
        with concurrent.futures.ThreadPoolExecutor(max_workers=load_positive_int("api.max_workers", fallback_key="max_workers", default=1)) as executor:
            futures = []
            for i, chunk in enumerate(chunks):
                future = executor.submit(translate_chunk, chunk, chunks, theme_prompt, i)
                futures.append(future)
            results = []
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
                progress.update(task, advance=1)

    results.sort(key=lambda x: x[0])  # Sort results based on original order

    # 💾 Save results to lists and Excel file
    src_text, trans_text = [], []
    results_by_index = {r[0]: r for r in results}
    for i, chunk in enumerate(chunks):
        chunk_lines = chunk.split('\n')
        src_text.extend(chunk_lines)

        matched = results_by_index.get(i)
        if matched is None:
            raise ValueError(f"Translation missing for chunk {i}")
        trans_lines = matched[2].split('\n')
        if len(trans_lines) != len(chunk_lines):
            raise ValueError(
                f"Translation line count mismatch for chunk {i}: "
                f"expected {len(chunk_lines)}, got {len(trans_lines)}"
            )
        trans_text.extend(trans_lines)
    
    # Trim long translation text
    df_text = pd.read_excel(_2_CLEANED_CHUNKS)
    df_text['text'] = df_text['text'].str.strip('"').str.strip()
    df_translate = pd.DataFrame({'Source': src_text, 'Translation': trans_text})
    subtitle_output_configs = [('trans_subs_for_audio.srt', ['Translation'])]
    df_time = align_timestamp(df_text, df_translate, subtitle_output_configs, output_dir=None, for_display=False)
    console.print(df_time)
    # Apply check_len_then_trim concurrently to rows whose duration > min_trim_duration.
    # Previously df_time.apply(...) ran serially, blocking for minutes when many lines
    # needed LLM shortening.
    min_trim_dur = load_key("min_trim_duration")
    trim_indices = [idx for idx, row in df_time.iterrows() if row['duration'] > min_trim_dur]
    if trim_indices:
        trim_workers = min(
            len(trim_indices),
            load_positive_int("api.max_workers", fallback_key="max_workers", default=1),
        )
        if trim_workers <= 1:
            for idx in trim_indices:
                df_time.at[idx, 'Translation'] = check_len_then_trim(
                    df_time.at[idx, 'Translation'], df_time.at[idx, 'duration']
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=trim_workers) as executor:
                future_to_idx = {
                    executor.submit(
                        check_len_then_trim,
                        df_time.at[idx, 'Translation'],
                        df_time.at[idx, 'duration'],
                    ): idx
                    for idx in trim_indices
                }
                for future in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    df_time.at[idx, 'Translation'] = future.result()
    console.print(df_time)
    
    df_time.to_excel(_4_2_TRANSLATION, index=False)
    console.print("[bold green]✅ Translation completed and results saved.[/bold green]")

if __name__ == '__main__':
    translate_all()