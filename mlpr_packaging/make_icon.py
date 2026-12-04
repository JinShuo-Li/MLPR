"""Build the Windows application icon from the existing idle scan-head sprite."""

from pathlib import Path

from PIL import Image, ImageChops, ImageDraw


ASSETS = Path(__file__).resolve().parent.parent / 'mlpr_gui/assets'


def main():
    with Image.open(ASSETS / 'scan_head.png') as sheet:
        frame = sheet.convert('RGB').crop((540, 288, 720, 432))
    background = (13, 17, 23)
    difference = ImageChops.difference(frame, Image.new('RGB', frame.size, background)).convert('L')
    bounds = difference.point(lambda value: 255 if value > 9 else 0).getbbox()
    probe = frame.crop(bounds)
    scale = min(202 / probe.width, 203 / probe.height)
    probe = probe.resize((round(probe.width * scale), round(probe.height * scale)), Image.Resampling.LANCZOS)
    icon = Image.new('RGBA', (256, 256))
    tile = ImageDraw.Draw(icon)
    tile.rounded_rectangle((5, 5, 250, 250), radius=40, fill=background, outline='#345563', width=6)
    icon.paste(probe, ((256 - probe.width) // 2, (256 - probe.height) // 2))
    icon.save(ASSETS / 'mlpr.ico', sizes=[(n, n) for n in (16, 24, 32, 40, 48, 64, 128, 256)])


if __name__ == '__main__':
    main()
