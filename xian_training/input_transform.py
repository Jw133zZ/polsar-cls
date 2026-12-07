"""Deterministic input parameters, saved in each checkpoint configuration."""
import numpy as np
from scipy.ndimage import uniform_filter
def prepare_image(raw,config):
    image=raw.reshape(512,512,9,order='F').astype('float32')
    window=int(config.get('speckle_window',1))
    if window>1:
        # Recover the supplied coherency components, apply a common boxcar filter,
        # then retain the existing asinh transform.
        physical=np.sinh(image.astype('float64'))*.01
        physical=uniform_filter(physical,size=(window,window,1),mode='reflect')
        image=np.arcsinh(physical/.01).astype('float32')
    if config.get('input_mean') is not None:
        image=(image-np.array(config['input_mean'],dtype='float32'))/np.array(config['input_std'],dtype='float32')
    pad=int(config['patch_size'])//2
    return np.pad(image,((pad,pad),(pad,pad),(0,0)),mode='symmetric')

