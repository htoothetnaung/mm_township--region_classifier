#!/usr/bin/env python3
"""
Create presentation charts for the NRC township dataset.

Usage:
    python visualize_nrc_data.py
    python visualize_nrc_data.py --input nrc_codes_unicode.json --output-dir presentation_charts
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REGION_NAMES = {
    '1': 'Kachin State',
    '2': 'Kayah State',
    '3': 'Kayin State',
    '4': 'Chin State',
    '5': 'Sagaing Region',
    '6': 'Tanintharyi Region',
    '7': 'Bago Region (East)',
    '8': 'Magway',
    '9': 'Mandalay, Naypyitaw',
    '10': 'Mon',
    '11': 'Rakhine',
    '12': 'Yangon Region',
    '13': 'Shan State',
    '14': 'Ayeyarwaddy',
}


MYANMAR_SYLLABLE_BREAK_RE = re.compile(
    "(?<!\u1039)(?=[\u1000-\u1021](?![\u103a\u1039]))"
)


def syllable_segment(text):
    return [part for part in MYANMAR_SYLLABLE_BREAK_RE.sub(' ', str(text)).split() if part]


def load_nrc_data(path):
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    records = []
    for item in data:
        names = item.get('names', [])
        code_roman = item.get('code_roman', {})
        sample_code = code_roman.get('C', '')

        if not names or '/' not in sample_code:
            continue

        township_name = str(names[0]).strip()
        region_code = sample_code.split('/')[0].strip()
        township_code = sample_code.split('/')[1].strip()
        syllables = syllable_segment(township_name)

        records.append({
            'township_name': township_name,
            'region_code': region_code,
            'region_name': REGION_NAMES.get(region_code, 'Unknown'),
            'township_code': township_code,
            'char_length': len(township_name),
            'syllable_count': len(syllables),
            'first_syllable': syllables[0] if syllables else '',
        })

    return pd.DataFrame(records)


def save_bar_region_counts(df, output_dir):
    counts = (
        df.groupby(['region_code', 'region_name'])
        .size()
        .reset_index(name='township_count')
    )
    counts['region_num'] = counts['region_code'].astype(int)
    counts = counts.sort_values('region_num')
    counts['label'] = counts['region_code'] + ' - ' + counts['region_name']

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(counts['label'], counts['township_count'], color='#2f6f8f')
    ax.invert_yaxis()
    ax.set_title('Township Count by NRC Region', fontsize=16, weight='bold')
    ax.set_xlabel('Number of Townships')
    ax.set_ylabel('Region')
    ax.grid(axis='x', linestyle='--', alpha=0.35)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.8, bar.get_y() + bar.get_height() / 2, str(int(width)),
                va='center', fontsize=10)

    fig.tight_layout()
    path = output_dir / '01_region_township_counts.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def save_region_share_pie(df, output_dir):
    counts = df['region_code'].value_counts().sort_index(key=lambda s: s.astype(int))
    labels = [f'Region {code}' for code in counts.index]

    fig, ax = plt.subplots(figsize=(9, 9))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.78,
        textprops={'fontsize': 9},
    )
    ax.set_title('Share of Township Records by Region', fontsize=16, weight='bold')
    ax.axis('equal')

    fig.tight_layout()
    path = output_dir / '02_region_share_pie.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def save_length_distribution(df, output_dir):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hist(df['char_length'], bins=range(1, int(df['char_length'].max()) + 2),
            color='#6c9a8b', edgecolor='white')
    ax.set_title('Township Name Length Distribution', fontsize=16, weight='bold')
    ax.set_xlabel('Characters in Township Name')
    ax.set_ylabel('Number of Townships')
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    mean_len = df['char_length'].mean()
    ax.axvline(mean_len, color='#c44900', linestyle='--', linewidth=2,
               label=f'Mean length: {mean_len:.1f}')
    ax.legend()

    fig.tight_layout()
    path = output_dir / '03_name_length_distribution.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def save_syllable_distribution(df, output_dir):
    counts = df['syllable_count'].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(counts.index.astype(str), counts.values, color='#8f5d5d')
    ax.set_title('Township Name Syllable Count Distribution', fontsize=16, weight='bold')
    ax.set_xlabel('Number of Syllables')
    ax.set_ylabel('Number of Townships')
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.5, str(int(height)),
                ha='center', va='bottom', fontsize=10)

    fig.tight_layout()
    path = output_dir / '04_syllable_count_distribution.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def save_class_imbalance_chart(df, output_dir):
    counts = df['region_code'].value_counts().reset_index()
    counts.columns = ['region_code', 'township_count']
    counts['region_code'] = counts['region_code'].astype(str)
    counts['region_num'] = counts['region_code'].astype(int)
    counts = counts.sort_values('township_count', ascending=False)
    counts['label'] = 'Region ' + counts['region_code']

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(counts['label'], counts['township_count'], color='#5f5f8f')
    ax.set_title('Class Imbalance: Largest to Smallest Regions', fontsize=16, weight='bold')
    ax.set_xlabel('Region')
    ax.set_ylabel('Township Count')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.8, str(int(height)),
                ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    path = output_dir / '05_class_imbalance.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def save_summary_table(df, output_dir):
    summary = (
        df.groupby(['region_code', 'region_name'])
        .agg(
            township_count=('township_name', 'count'),
            avg_char_length=('char_length', 'mean'),
            avg_syllable_count=('syllable_count', 'mean'),
        )
        .reset_index()
    )
    summary['region_num'] = summary['region_code'].astype(int)
    summary = summary.sort_values('region_num').drop(columns=['region_num'])
    summary['avg_char_length'] = summary['avg_char_length'].round(2)
    summary['avg_syllable_count'] = summary['avg_syllable_count'].round(2)

    path = output_dir / 'region_summary.csv'
    summary.to_csv(path, index=False, encoding='utf-8-sig')
    return path


def save_top_first_syllables(df, output_dir, top_n=15):
    syllable_counts = Counter(s for s in df['first_syllable'] if s)
    top_items = syllable_counts.most_common(top_n)
    top_df = pd.DataFrame(top_items, columns=['first_syllable', 'count'])

    path = output_dir / 'top_first_syllables.csv'
    top_df.to_csv(path, index=False, encoding='utf-8-sig')
    return path


def main():
    parser = argparse.ArgumentParser(description='Visualize NRC township dataset')
    parser.add_argument('--input', default='nrc_codes_unicode.json', help='Input NRC JSON file')
    parser.add_argument('--output-dir', default='presentation_charts', help='Directory for charts')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_nrc_data(args.input)
    if df.empty:
        raise SystemExit('No township records found. Check the input JSON file.')

    dataset_path = output_dir / 'nrc_township_dataset.csv'
    df.to_csv(dataset_path, index=False, encoding='utf-8-sig')

    outputs = [
        dataset_path,
        save_summary_table(df, output_dir),
        save_top_first_syllables(df, output_dir),
        save_bar_region_counts(df, output_dir),
        save_region_share_pie(df, output_dir),
        save_length_distribution(df, output_dir),
        save_syllable_distribution(df, output_dir),
        save_class_imbalance_chart(df, output_dir),
    ]

    print('=' * 70)
    print('NRC Dataset Visualization Complete')
    print('=' * 70)
    print(f'Total townships: {len(df)}')
    print(f'Total regions: {df["region_code"].nunique()}')
    print(f'Output directory: {output_dir.resolve()}')
    print('\nGenerated files:')
    for path in outputs:
        print(f'  - {path}')


if __name__ == '__main__':
    main()
