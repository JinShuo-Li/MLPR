"""Verify publication PDF typography, embedding, and page bounds."""

from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess

import pymupdf

PAPER = Path(__file__).resolve().parents[1]
EXPECTED_SIZE = 10*72/72.27
FIGURE_SIZE = 8*72/72.27
TITLE_SIZE = 18*72/72.27


def inspect(path, figure=False):
    document = pymupdf.open(path)
    fonts, sizes = Counter(), Counter()
    scripts, outside = [], []
    for page in document:
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    fonts[span['font']] += len(span['text'])
                    sizes[round(span['size'], 3)] += len(span['text'])
                    if 'TimesNewRoman' in span['font']:
                        size=span['size']
                        if figure:
                            if abs(size-FIGURE_SIZE)>.02:
                                raise ValueError(f'Unexpected figure text size: {path}, {span}')
                        elif abs(size-TITLE_SIZE)<.02:
                            if page.number!=0 or span['bbox'][1]>200 or 'Bold' not in span['font']:
                                raise ValueError('Only the paper title may use 18-point text.')
                        elif abs(size-EXPECTED_SIZE)<.02 or abs(size-FIGURE_SIZE)<.02:
                            pass
                        elif size<9:
                            scripts.append(span['text'])
                        else:
                            raise ValueError(f'Unexpected body text size: {path}, {span}')
                    elif not span['font'].startswith('TeXGyreTermesMath'):
                        raise ValueError(f'Unexpected font: {path}, {span["font"]}')
                    if not page.rect.contains(pymupdf.Rect(span['bbox'])):
                        outside.append(span['text'])
        if abs(page.rect.width-612)>.1 or abs(page.rect.height-792)>.1:
            if not figure:
                raise ValueError('Manuscript page size must be letter.')
    if outside:
        raise ValueError(f'Text outside the PDF page: {path}: {outside}')
    if figure and (scripts or any(not name.startswith('TimesNewRoman') for name in fonts)):
        raise ValueError('All figure text must be the same 8-point Times New Roman family.')
    font_listing = subprocess.check_output(['pdffonts', str(path)], text=True)
    for line in font_listing.splitlines()[2:]:
        if not line.strip():
            continue
        fields = line.split()
        if fields[-5] != 'yes' or 'Type 3' in line:
            raise ValueError('A PDF font is unembedded or Type 3: '+line)
    text=''.join(p.get_text() for p in document)
    if not figure and ('??' in text or 'Anonymous Authors' in text or 'Placeholder.' in text):
        raise ValueError('Unresolved manuscript content remains.')
    return {'pages':len(document),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'embedded_fonts':dict(fonts),'text_sizes_pdf_pt':dict(sizes),'out_of_page_text':outside,
            'relative_math_script_text_count':sum(len(s) for s in scripts),
            'vector_path_count':sum(len(page.get_drawings()) for page in document),
            'embedded_image_resolutions':[[i['width'],i['height']] for page in document for i in page.get_image_info()]}


def main():
    files={'main':PAPER/'main.pdf','supplementary':PAPER/'supplementary.pdf'}
    files.update({name:PAPER/'figures'/f'{name}.pdf' for name in ['teaser','architecture','components','trajectory']})
    result={name:inspect(path,figure=name not in ['main','supplementary']) for name,path in files.items()}
    assert result['main']['pages']<=8
    for name in ['teaser','architecture','components','trajectory']:
        assert result[name]['vector_path_count']>0 and result[name]['embedded_fonts']
    assets=json.loads((PAPER/'assets/architecture/manifest.json').read_text())
    images=result['architecture']['embedded_image_resolutions']
    assert images.count(assets['source_resolution_wh'])>=2
    assert images.count([256,64])>=3
    result['architecture_asset_manifest_sha256']=hashlib.sha256((PAPER/'assets/architecture/manifest.json').read_bytes()).hexdigest()
    for name in ['main','supplementary']:
        assert pymupdf.open(files[name]).metadata['author']=='Jinshuo Li'
        document_text=''.join(p.get_text() for p in pymupdf.open(files[name]))
        if 'First and corresponding author' in document_text or 'Shanghai Jiao Tong University' in document_text:
            raise ValueError('The removed author role or affiliation reappeared.')
        log=(PAPER/(name+'.log')).read_text()
        if re.search(r'Overfull \\hbox|Missing character:|There were undefined references|Citation .* undefined',log):
            raise ValueError('A layout, glyph, reference, or citation warning remains.')
    bibliography=(PAPER/'main.bbl').read_text()
    if re.search(r'https?://|www\.|\\url\{',bibliography):
        raise ValueError('URLs must not be printed in the bibliography.')
    result['figure_generator_sha256']=hashlib.sha256((PAPER/'scripts/build_figures.py').read_bytes()).hexdigest()
    result['typography']={'text_family':'Times New Roman','body_tex_point_size':10,'title_tex_point_size':18,'figure_tex_point_size':8,
                          'figure_pdf_point_size':FIGURE_SIZE,'math_symbols':'TeX Gyre Termes Math; standard script sizing',
                          'figure_insertion_width_inches':6.875,'pymupdf_version':importlib.metadata.version('PyMuPDF')}
    result['training_snapshot']=json.loads((PAPER/'evidence/snapshot.json').read_text())['counter_policy']
    (PAPER/'evidence/build_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Verified main/supplement, four vector figures, embedded fonts, exact text sizes, and page bounds.')


if __name__=='__main__':
    main()
