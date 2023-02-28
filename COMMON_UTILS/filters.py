import numpy as np



class ResonantFilter:
    '''
    Simple resonant filter, from
    https://www.musicdsp.org/en/latest/Filters/29-resonant-filter.html
    '''
    
    def __init__(self, mode='lp', sr=44100, cutoff=2000, q=0.7):
        self.mode = mode
        self.sr = sr
        self.cutoff = cutoff
        self.q = q
        self.buffs = [0.0, 0.0]
        self.fb = 0.0
        self.f = 0.0
        
        self._calc()
        
    def setCutoff(self, cutoff):
        self.cutoff = cutoff
        self._calc()
        
    def setQ(self, q):
        self.q = q
        self._calc()
        
    def _calc(self):
        self.f = 2.0*np.sin(np.pi*self.cutoff/self.sr)
        self.fb = self.q + self.q/(1.0 - self.f)
        
    def process(self, samples):
        filtered = np.zeros_like(samples)
        
        for i, sample in enumerate(samples):
            hp = sample - self.buffs[0]
            bp = self.buffs[0] - self.buffs[1]
            self.buffs[0] = self.buffs[0] + self.f * (hp + self.fb * bp)
            self.buffs[1] = self.buffs[1] + self.f * (self.buffs[0] - self.buffs[1]);
            
            if self.mode == 'lp':
                filtered[i] = self.buffs[1]
            elif self.mode == 'bp':
                filtered[i] = bp
            else:
                filtered[i] = hp
        
        return filtered


class VCFilter:
    '''
    Implementation of this algorithm for Moog-style Low Pass VCF
    https://www.musicdsp.org/en/latest/Filters/24-moog-vcf.html
    '''
    def __init__(self, sr=44100, cutoff=2000, resonance=0.4):
        self.sr = sr
        self.cutoff = cutoff
        self.resonance = resonance
        self.ys = [0.0, 0.0, 0.0, 0.0]
        self.oldx = 0.0
        self.oldys = [0.0, 0.0, 0.0]
        self.r = 0.0
        self.p = 0.0
        self.k = 0.0
        
        self._calc()
        
    def setCutoff(self, cutoff):
        self.cutoff = cutoff
        self._calc()
        
    def setResonance(self, resonance):
        self.resonance = resonance
        self._calc()
        
    def _calc(self):
        f = (2.0*self.cutoff) / self.sr
        self.k = 3.6*f - 1.6*f*f - 1.0
        self.p = (self.k+1.0)*0.5
        t = (1.0 - self.p)*1.386249
        t2 = 12.0 + t*t
        self.r = self.resonance*(t2+6.0*t)/(t2-6.0*t)
        
    def process(self, samples):
        filtered = np.zeros_like(samples)
        
        for i, sample in enumerate(samples):
            x = sample - self.r*self.ys[3]
            self.ys[0] =          x*self.p +     self.oldx*self.p - self.k*self.ys[0]
            self.ys[1] = self.ys[0]*self.p + self.oldys[0]*self.p - self.k*self.ys[1]
            self.ys[2] = self.ys[1]*self.p + self.oldys[1]*self.p - self.k*self.ys[2]
            self.ys[3] = self.ys[2]*self.p + self.oldys[2]*self.p - self.k*self.ys[3]
            
            self.ys[3] -= (self.ys[3]**3)/6.0
            
            self.oldx = x;
            self.oldys[0] = self.ys[0]
            self.oldys[1] = self.ys[1]
            self.oldys[2] = self.ys[2]
            
            filtered[i] = self.ys[3]
            
        return filtered