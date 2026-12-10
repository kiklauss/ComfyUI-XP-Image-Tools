"""Task-owned disk arrays and chunked copies; never touch user source files."""
from pathlib import Path
import tempfile,subprocess,sys,json,os,shutil
import numpy as np
from .core import PeriodicTTPError

STREAM_THRESHOLD=80_000_000


def stream_io_command(command, config_path=None):
    arguments=[command]+([] if config_path is None else [str(config_path)])
    if getattr(sys,'frozen',False):
        return [sys.executable,'--stream-io',*arguments]
    return [sys.executable,'-X','utf8',str(Path(__file__).with_name('stream_io.py')),*arguments]


class LargeWorkspace:
    def __init__(self,parent,pixels):
        parent=Path(parent).resolve();parent.mkdir(parents=True,exist_ok=True)
        required=int(pixels*24+1024**3)
        if shutil.disk_usage(parent).free<required:
            raise PeriodicTTPError(f'超大图需要约 {required/1024**3:.1f} GiB 可用缓存磁盘空间。')
        self.temp=tempfile.TemporaryDirectory(prefix='PeriodicTTP-06-',dir=parent)
        self.root=Path(self.temp.name);self.maps=[];self.index=0
        self.metadata={'mode':'disk_backed_full_resolution','scratch_budget_bytes':required,
                       'source_rgb_resampled':False,'array_copy_rows':128,'io_backend':'libvips_subprocess'}

    def __enter__(self):return self

    def __exit__(self,*args):
        for a in self.maps:
            if not a._mmap.closed:a._mmap.close()
        self.maps.clear();self.temp.cleanup()

    def path(self,suffix):
        self.index+=1
        return self.root/f'{self.index:03d}{suffix}'

    def empty(self,shape,dtype=np.uint8):
        a=np.memmap(self.path('.raw'),dtype=dtype,mode='w+',shape=shape)
        self.maps.append(a);return a

    def copy(self,array):
        out=self.empty(array.shape,array.dtype)
        for start in range(0,len(array),128):out[start:start+128]=array[start:start+128]
        return out

    def zeros(self,shape):
        # A newly extended raw file is zero-filled by the OS.
        return self.empty(shape)

    def wrap_rows(self,array,padding):
        out=self.empty((len(array)+2*padding,)+array.shape[1:],array.dtype)
        for start in range(0,len(out),128):
            indices=(np.arange(start,min(start+128,len(out)))-padding)%len(array)
            out[start:start+128]=array[indices]
        return out

    def release(self,array):
        if isinstance(array,np.memmap) and not array._mmap.closed:
            array._mmap.close()

    def _io(self,command,config):
        path=self.path('.json');path.write_text(json.dumps(config,ensure_ascii=False),encoding='utf8')
        p=subprocess.run(stream_io_command(command,path),
            capture_output=True,text=True,encoding='utf8',
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if p.returncode:
            try:message=json.loads(p.stderr or p.stdout)['error']
            except Exception:message=(p.stderr or p.stdout)[-1200:]
            raise PeriodicTTPError('超大图读写失败：'+message)
        self.metadata['io_versions']=json.loads(p.stdout)

    def load(self,path,width,height):
        raw=self.path('.raw');self._io('decode',{'input':str(path),'raw':str(raw)})
        if raw.stat().st_size!=width*height*3:raise PeriodicTTPError('解码后的原图尺寸不匹配。')
        a=np.memmap(raw,mode='r',dtype=np.uint8,shape=(height,width,3));self.maps.append(a)
        return a

    def preview(self,array):
        from PIL import Image
        out=self.path('.png')
        self._io('preview',{'raw':str(array.filename),'width':array.shape[1],'height':array.shape[0],'output':str(out)})
        with Image.open(out) as im:return np.asarray(im,dtype=np.float32)

    def save(self,array,output,info=None):
        output=Path(output)
        if output.exists():raise PeriodicTTPError('输出文件已存在，请使用新的文件名。')
        info=info or {}
        if not any(array is item for item in self.maps) or not array.flags.c_contiguous:array=self.copy(array)
        array.flush()
        config={'raw':str(array.filename),'width':array.shape[1],'height':array.shape[0],
                'bands':3 if array.ndim==3 else 1,'output':str(output)}
        # TIFF resolution values may be Pillow IFDRational objects. Preserve
        # their numeric values while making the subprocess JSON serializable.
        from .core import output_dpi
        dpi = output_dpi(info)
        if dpi:config['dpi']=[float(value) for value in dpi]
        if info.get('icc_profile'):
            icc=self.path('.icc');icc.write_bytes(info['icc_profile']);config['icc']=str(icc)
        try:self._io('encode',config)
        except Exception:
            # Only this newly selected output may have been partially written.
            if output.is_file():output.unlink()
            raise


def compose(dest,first,second,mask):
    for start in range(0,len(dest),128):
        sl=slice(start,start+128)
        dest[sl]=np.where(mask[sl,:,None]>0,first[sl],second[sl])
