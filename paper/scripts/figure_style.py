"""Use embedded Times New Roman at the final 8-point publication size."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt

WIDTH = 6.875
FONT_SIZE = 8 * 72 / 72.27  # PDF points equivalent to 8 TeX points.


def configure():
    directory = Path('/usr/local/share/fonts/times-new-roman')
    if directory.exists():
        for path in directory.glob('*.TTF'):
            font_manager.fontManager.addfont(str(path))
    font_manager.findfont(font_manager.FontProperties(family='Times New Roman'), fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': FONT_SIZE,
        'axes.labelsize': FONT_SIZE, 'axes.titlesize': FONT_SIZE, 'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE, 'legend.fontsize': FONT_SIZE, 'figure.titlesize': FONT_SIZE,
        'image.interpolation': 'none', 'image.resample': False, 'image.composite_image': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False,
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold',
        'mathtext.cal': 'Times New Roman', 'mathtext.sf': 'Times New Roman',
        'mathtext.tt': 'Times New Roman', 'mathtext.fallback': None})
