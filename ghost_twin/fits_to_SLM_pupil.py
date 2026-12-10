import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline
from astropy.io import fits
from skimage.transform import resize
from scipy.ndimage import rotate


def resize_img(img, new_size, preserve_range=True, mode='reflect',
            anti_aliasing=True):

	"""
    Resize the pupil image to the desired SLM size.

	img = array of the pupil mask
	new_size = desired to extrapolate to (1152x1152 for GHOST)

    """
	
	requirement = "new_size must be an int or a tuple/list of size 2."
	assert type(new_size) in [int, tuple, list], requirement
	if type(new_size) is int:
		new_size = (new_size, new_size)
	else:
		assert len(new_size) == 2, requirement
	assert img.ndim in [2, 3], 'image must be a frame (2D) or a cube (3D)'
	if img.ndim == 3:
		new_size = (len(img), *new_size)
	if new_size != img.shape:
		img = np.float32(resize(np.float32(img), new_size, preserve_range=preserve_range, 
		                        mode=mode, anti_aliasing=anti_aliasing))
	return img



def pupil_mask_gen(filename, slm_size, rot_angle, binary=True):
	"""
	Generate the pupil mask from a .fits file. Data from the .fits file
	is pulled as a np.array and resized for the SLM. If the important mask
	is a gradient, it can be turned into a binary one instead.

	filename = path to the .fits file
	slm_size = px size of SLM (1152x1152 for GHOST)
	binary = True/False, whether the mask is converted to binary values of (1,0)


	"""
	datafile = fits.open(filename)
	pupil_mask=np.array(datafile[0].data)
	pupil_mask = rotate(pupil_mask, rot_angle, reshape=False)
	pupil_resized = resize_img(pupil_mask, slm_size)
	if binary==True:
		pupil_resized = np.array(pupil_resized <= 0.5)
		pupil_resized = pupil_resized.astype(int)
	return pupil_resized

		
def obstruction_tilt(obstruction, grid_size=1152):
	"""
	Apply tilt to the obstructed area to deflect light.
	
	"""
	TT_mod_factor = 200
	x = np.linspace(0,255,(grid_size))
	y = np.arange(grid_size)
	xx,yy = np.meshgrid(y,x)

	pupil_tilt = np.zeros_like(obstruction)
	pupil_tilt[obstruction == 1] = 0
	pupil_tilt += obstruction * np.int32(yy*TT_mod_factor) % 255
	return pupil_tilt
    

# filename = '/Users/iremsu/Desktop/iremsus_codes/METIS_stops/GHOST_ELT_pupil/ls_SPM-N-b_1385.fits'
filename='/Users/iremsu/Desktop/iremsus_codes/METIS_stops/GHOST_ELT_pupil/ls_SPM-N-b-s_10000.fits'
pupil_mask = pupil_mask_gen(filename, 1152, 180)
pupil_tilt = obstruction_tilt(pupil_mask)
np.save('/Users/iremsu/Desktop/iremsus_codes/METIS_stops/GHOST_ELT_pupil/symmetric_SLM.npy', pupil_tilt)
# print(pupil_mask)

# data = np.load('/Users/iremsu/Desktop/iremsus_codes/METIS_stops/SLM/SLM_shape.npy')

# print(data)

plt.figure()
plt.imshow(pupil_tilt)
# plt.imshow(pupil_resized)
plt.savefig('/Users/iremsu/Desktop/iremsus_codes/METIS_stops/GHOST_ELT_pupil/pupil_symm_tilt.png')

