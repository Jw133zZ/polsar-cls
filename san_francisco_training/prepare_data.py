"""Convert the local PolSARpro San Francisco T3 and RGB ground truth to training MAT files."""
import argparse
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.io import savemat

OUTPUT = Path(__file__).parent / 'data'
CHANNELS = ['T11', 'T22', 'T33', 'T12_real', 'T12_imag',
            'T13_real', 'T13_imag', 'T23_real', 'T23_imag']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Local PolSARpro dataset directory')
    source = parser.parse_args().source
    image = np.stack([np.fromfile(source/'T3'/(name+'.bin'), dtype='<f4')
                      .reshape(1800, 1380) for name in CHANNELS], axis=-1)
    assert np.isfinite(image).all()
    # Fixed transform uses neither fitted test statistics nor labels.
    image = np.arcsinh(image / .01).astype('float32')
    rgb = np.array(Image.open(source/'standard image'/'Ground truth map.bmp').convert('RGB'))
    gt = np.zeros((1800, 1380), dtype=np.uint8)
    for label, color in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255), (255, 255, 0)], 1):
        gt[np.all(rgb == color, axis=-1)] = label
    assert np.all(np.any(rgb != 255, axis=-1) == (gt > 0))
    OUTPUT.mkdir(exist_ok=True)
    savemat(OUTPUT/'ALLData.mat', {'ALLData': image.reshape(-1, 9, order='F')})
    savemat(OUTPUT/'label.mat', {'label': gt})
    metadata = {'source': str(source), 'channels': CHANNELS,
                'transform': 'asinh(T3_component / 0.01)',
                'classes': {'0':'background','1':'blue','2':'green','3':'red','4':'magenta','5':'yellow'},
                'shape': [1800, 1380, 9],
                'counts': np.bincount(gt.ravel()).tolist()}
    (OUTPUT/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf8')
    print(metadata)

if __name__ == '__main__':
    main()
