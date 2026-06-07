"""
 -----------------------------------------------------------------------------
Created: 08.02.2021, 21:43
 -----------------------------------------------------------------------------
Author: Matthieu Scherpf
Email: Matthieu.Scherpf@tu-dresden.de
Website: https://becuriouss.github.io/matthieuscherpf/
 -----------------------------------------------------------------------------
Purpose: Die hier definierte Klasse extrahiert den Blutvolumenpuls (auch als PPG bezeichnet) aus einem Bild. Essentiell ist die vorherige Anwendung einer Hautdetektion bspw. auf Basis einer Schwellwerterkennung. Das genaue Verständnis dieses Programmcodes ist für das Praktikum nicht notwendig!
 -----------------------------------------------------------------------------
"""

# -----------------------------------------------------------------------------
# Import benötigter python Pakete bzw. Module
# -----------------------------------------------------------------------------
import cv2
import numpy as np
from scipy import signal, interpolate
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time


class PPGExtractor():

    def __init__(self, sample_freq=30, plot_secs=10, execs=10):

        self.sample_freq = sample_freq
        self.plot_secs = plot_secs
        self.execs = execs
        self.name = 'imaging photoplethysmogram'
        cv2.namedWindow(self.name, cv2.WINDOW_AUTOSIZE)
        self.fig, self.axs = plt.subplots(1, 1, figsize=(5, 5))
        self.pm = np.array([
            [0,   1,  -1],
            [-2,   1,   1]
        ])
        self.tmp_norm_n_frames = int(np.ceil(self.sample_freq * 1.6))
        self.rgb_seq = np.zeros(
            (self.sample_freq * self.plot_secs + self.execs+1, 3))
        self.rgb_ts = np.zeros(
            (self.sample_freq * self.plot_secs + self.execs+1, 1))
        self.counter = 0
        self.exec_counter = 0

    def process_frame(self, frame):
        """Diese Methode wertet das übergebene Bild aus und zeigt es im entsprechenden Fenster an. Hierfür wird direkt auf die Klasse CustomWindow zurückgegriffen.
        """

        n_skin_pixels = np.sum(frame != 0) / 3
        self.rgb_seq[self.counter, :] = (
            np.sum(frame, axis=(0, 1))/n_skin_pixels)
        self.rgb_ts[self.counter] = time.time()
        self.counter += 1
        self.exec_counter += 1

        if (self.counter >= self.sample_freq * self.plot_secs + 1) \
                and self.exec_counter % self.execs == 0:
            bvp = self._extract_bvp().squeeze()
            i_end = bvp.shape[0] - int(self.sample_freq * 1.6)
            i_start = i_end - int(self.sample_freq * 3)
            self.axs.cla()
            sos = signal.butter(8, (0.5, 4.0), btype='bandpass',
                                fs=self.sample_freq, output='sos')
            y = signal.sosfilt(sos, bvp)[i_start:i_end]
            self.axs.plot(y)
            self.fig.canvas.draw()
            # Nutze frombuffer und buffer_rgba für moderne Python-Versionen
            img = np.frombuffer(self.fig.canvas.buffer_rgba(), dtype=np.uint8)
            # Reshape auf 4 Kanäle (RGBA), da Matplotlib standardmäßig so ausgibt
            # Konvertierung von RGBA zu BGR für die korrekte OpenCV-Anzeige
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            cv2.imshow(self.name, img)
            self.rgb_seq = np.roll(self.rgb_seq, -self.execs, axis=0)
            self.rgb_ts = np.roll(self.rgb_ts, -self.execs, axis=0)

            if (self.counter >= self.sample_freq * self.plot_secs + 1) \
                    and self.exec_counter % (3*self.execs) == 0:
                hr = self._compute_hr_from_spectrum_max(bvp, self.sample_freq)
                print('Heart rate estimation: {:>4.2f}'.format(hr))

            self.counter -= self.execs

    def _extract_bvp(self):

        # compute bvp
        rgb_seq = self._resample_seq()
        n = self.rgb_seq.shape[0]  # number of sample points, i.e. frames
        h = np.zeros((1, n))
        c = self.rgb_seq
        # loop over overlapping windows
        for i in range(n):
            m = i - self.tmp_norm_n_frames
            if m >= 0:
                # temporal normalization
                cn = c[m:i] / np.mean(c[m:i], axis=0)
                # projection
                s = np.matmul(self.pm, np.transpose(cn))
                s1 = s[0, :]
                s2 = s[1, :]
                # tuning
                hi = s1 + (s1.std() / s2.std()) * s2
                # overlap-adding
                h[0, m:i] = h[0, m:i] + (hi - hi.mean())/hi.std()

        return h.squeeze()[:, np.newaxis]

    def _resample_seq(self):

        seq = self.rgb_seq.squeeze()
        seq_ts = self.rgb_ts.squeeze()
        # convert to int to avoid precision errors
        period = 1/self.sample_freq

        seq_ts_new = np.arange(seq_ts[0], seq_ts[-1], period)
        seq_new = np.zeros((len(seq_ts_new), 3))
        for i in range(seq.shape[1]):
            interp_func = interpolate.interp1d(seq_ts, seq[:, i])
            seq_new[:, i] = interp_func(seq_ts_new)

        return interp_func(seq_ts_new)

    def _compute_hr_from_spectrum_max(self,
                                      seq,
                                      sample_freq,
                                      freq_limits_bpm=(30, 200),
                                      freq_res_bpm=0.5,
                                      fft_window='hamming'):

        seq = seq.squeeze()
        freq_limits_hz = (freq_limits_bpm[0]/60, freq_limits_bpm[1]/60)
        nyquist = sample_freq/2
        n = (60*2*nyquist)/freq_res_bpm
        # compute periodogram and analyse roi
        freq, power = signal.periodogram(
            seq, fs=sample_freq, window=fft_window, nfft=n)
        roi = (freq >= freq_limits_hz[0]) & (freq <= freq_limits_hz[1])
        freq_roi = freq[roi]
        power_roi = power[roi]
        hr = freq_roi[np.argmax(power_roi)] * 60

        return hr