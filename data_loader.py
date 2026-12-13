"""Direct MNIST IDX/UBYTE or CSV parsing; no framework data loader."""
import gzip
import hashlib
import shutil
import tempfile
from pathlib import Path
import struct
import urllib.request
import numpy as np

BASE='https://storage.googleapis.com/cvdf-datasets/mnist/'
FILES={'train_images':'train-images-idx3-ubyte','train_labels':'train-labels-idx1-ubyte','test_images':'t10k-images-idx3-ubyte','test_labels':'t10k-labels-idx1-ubyte'}


MIRRORS = (BASE, 'https://ossci-datasets.s3.amazonaws.com/mnist/')
# SHA-256 of the four compressed CVDF files, in addition to IDX checks.
SHA256 = {
    'train_images': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train_labels': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
    'test_images': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    'test_labels': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}


def verify_archive(key, path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[key]:
        raise ValueError(f'Unexpected SHA-256 for {FILES[key]}.gz')
    return digest


def download_archive(key, dest):
    errors = []
    for base in MIRRORS:
        url = base + dest.name
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / dest.name
                with urllib.request.urlopen(url, timeout=30) as r, part.open('wb') as f:
                    shutil.copyfileobj(r, f)
                verify_archive(key, part)
                part.replace(dest)
                print(f'Downloaded {url}')
                return
        except (OSError, ValueError) as exc:
            errors.append(f'{url} ({exc})')
    raise OSError('MNIST download failed: ' + ' | '.join(errors))


def read_bytes(path):
    """Read raw or gzipped IDX data."""
    path=Path(path)
    if path.suffix=='.gz':
        with gzip.open(path,'rb') as f: return f.read()
    return path.read_bytes()


def read_images(path):
    """Parse big-endian IDX image header, validate length, normalize pixels."""
    raw=read_bytes(path)
    if len(raw)<16: raise ValueError('Truncated IDX image header')
    magic,n,r,c=struct.unpack('>IIII',raw[:16])
    if magic!=2051 or (r,c)!=(28,28) or n<=0 or len(raw)!=16+n*r*c:
        raise ValueError('Invalid IDX image data')
    return np.frombuffer(raw,dtype=np.uint8,offset=16).reshape(n,r*c).astype(np.float64)/255.


def read_labels(path):
    """Parse big-endian IDX label header and validate length."""
    raw=read_bytes(path)
    if len(raw)<8: raise ValueError('Truncated IDX label header')
    magic,n=struct.unpack('>II',raw[:8])
    if magic!=2049 or n<=0 or len(raw)!=8+n: raise ValueError('Invalid IDX label data')
    y=np.frombuffer(raw,dtype=np.uint8,offset=8).astype(np.int64)
    if np.any(y>9): raise ValueError('Invalid MNIST label')
    return y


def read_csv(path):
    """Read CSV with label in column 1, 784 pixel columns, optional header."""
    path=Path(path)
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        line=f.readline(); f.seek(0)
        skip=int(line.split(',')[0].strip().lower() in ('label','class'))
        a=np.loadtxt(f,delimiter=',',skiprows=skip,ndmin=2)
    if a.shape[1]!=785 or not np.isfinite(a).all(): raise ValueError('Expected label + 784 pixels')
    y=a[:,0]
    if np.any(y!=y.astype(int)) or np.any((y<0)|(y>9)) or np.any((a[:,1:]<0)|(a[:,1:]>255)):
        raise ValueError('Invalid MNIST CSV values')
    return a[:,1:]/255.,y.astype(np.int64)


def load_mnist(root, download=False):
    """Use local raw/gzip IDX or download original gzip files if requested."""
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    paths={}
    for key,name in FILES.items():
        p=root/name; gz=root/(name+'.gz')
        if not p.exists() and not gz.exists():
            if not download: raise FileNotFoundError(f'{p} (or .gz) missing; use --download or place files in data/')
            download_archive(key, gz)
        paths[key] = p if p.exists() else gz
        if paths[key] == gz:
            print(f'{gz.name} SHA-256={verify_archive(key, gz)}')
    xtr,ytr=read_images(paths['train_images']),read_labels(paths['train_labels'])
    xte,yte=read_images(paths['test_images']),read_labels(paths['test_labels'])
    if len(xtr)!=len(ytr) or len(xte)!=len(yte) or xtr.shape[1]!=784 or xte.shape[1]!=784:
        raise ValueError('MNIST image/label count or image dimension mismatch')
    if (len(ytr), len(yte)) != (60000, 10000):
        raise ValueError('Expected 60000 train and 10000 test labels')
    print('IDX verified: images magic=2051, 28x28; labels magic=2049, range 0..9')
    return xtr,ytr,xte,yte


def batches(x,y,batch_size,rng=None,shuffle=True):
    """Yield batches without dropping the last incomplete batch."""
    if len(x)!=len(y) or batch_size<=0: raise ValueError('Invalid batch input')
    idx=np.arange(len(x));
    if shuffle:
        (np.random.default_rng() if rng is None else rng).shuffle(idx)
    for i in range(0,len(idx),batch_size):
        ids=idx[i:i+batch_size]; yield x[ids],y[ids]
