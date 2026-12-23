# تراز — مستندات فارسی و مثال‌های درسی مهندسی صنایع

تراز جانشین متلب برای مهندسی صنایع است: نحو متلبی (ماتریس‌محور،
اندیس‌گذاری از ۱)، جعبه‌ابزار صنایع درون زبان، و راهنمای فارسی هر
تابع با `help`. هر بلوک کد این سند با برچسب `taraz` در مجموعهٔ تست
اجرا می‌شود؛ مثالی که کار نکند، تست را قرمز می‌کند.

## ۱. نصب و شروع

```bash
./taraz                  # محیط تعاملی
./taraz demo.m           # اجرای اسکریپت
./taraz -e "disp(eoq(10000,50,2))"
./install.sh             # نصب دستور taraz برای کاربر جاری
```

در محیط تعاملی `help` فهرست گروه‌بندی‌شدهٔ همهٔ تابع‌ها و
`help eoq` راهنمای یک تابع را نشان می‌دهد.

## ۲. زبان پایه: ماتریس، اندیس، حلقه، تابع

```taraz
A = [1 2; 3 4];
B = A * A;          % ضرب ماتریسی
C = A .* A;         % عنصر‌به‌عنصر
x = A(2, 1);        % اندیس از ۱: سطر ۲، ستون ۱
row = A(1, :);      % همهٔ ستون‌های سطر ۱
mask = A > 2;       % ماسک منطقی
big = A(mask);
s = 0;
for i = 1:10
    s = s + i;
end
disp(s)             % 55
```

```taraz
function y = sq(x)
    y = x * x;
end
f = @(x) x + 1;     % تابع بی‌نام
disp(sq(3) + f(1))  % 11
C = {1, 'a'; [1 2], @sqrt};
st.name = 'taraz';
st.phase = 50;
disp(st.name)
m = containers.Map({'a', 'b'}, {1, 2});  % نگاشت کلید/مقدار
m('c') = 3;
disp(m('c') + m.Count)                   % 6
function y = counter()
    persistent c          % میان فراخوانی‌ها می‌ماند، آغازش []
    if isempty(c), c = 0; end
    c = c + 1;
    y = c;
end
disp(counter() + counter())  % 1 + 2
global g
g = 10;                   % انبار سراسری مشترک با تابع‌ها
function y = scale(x, opts)
    arguments
        x (1,1) double {mustBePositive}
        opts.Factor (1,1) double = 2
    end
    y = x * opts.Factor;
end
disp(scale(3, 'Factor', 10))  % 30
```

## ۳. کنترل موجودی

EOQ مقدار سفارش اقتصادی، ROP نقطهٔ سفارش با موجودی اطمینان، EPQ
مدل تولید و newsvendor روزنامه‌فروش نرمال است.

```taraz
Q = eoq(10000, 50, 2);            % 707.107
[r, ss] = rop(20, 5, 4, 1.65);    % نقطهٔ سفارش و موجودی اطمینان
[Q2, Imax, TC] = epq(10000, 50, 2, 100, 40);
[Q3, cf, eshort, eleft, ecost] = newsvendor(100, 20, 9, 1);
disp(Q)
```

## ۴. نظریهٔ صف

خروجی mm1 و mmc بردار `[rho, L, Lq, W, Wq]` است.

```taraz
r = mm1(8, 10);     % [0.8, 4, 3.2, 0.5, 0.4]
r2 = mmc(8, 10, 2);
disp(r)
```

## ۵. مدیریت پروژه: CPM و PERT

جدول cpm ستون‌های `[ES EF LS LF slack critical]` دارد و path یک
مسیر بحرانی است؛ pert انحراف معیار مدت پروژه را هم می‌دهد.

```taraz
[tbl, T, path] = cpm([3 2 4], [0; 1; 2]);
[tbl2, T2, path2, sigma] = pert([2 1 3], [3 2 4], [4 3 5], [0; 1; 2]);
disp(T)
disp(path)
```

## ۶. برنامه‌ریزی تولید: MRP، بالانس خط، takt

```taraz
[rel, rec, proj, gross] = mrp([0 0 0 10 0 20; 0 0 0 0 0 0; 0 0 0 0 0 0], [0 2 0; 0 0 3; 0 0 0], [1 1 1], [0 5 0]);
[assign, loads, eff, idle, minSt] = linebal([6 5 4 3 2], [0 0; 1 0; 1 0; 2 3; 4 0], 10);
t = takt(450, 90);   % 5 دقیقه برای هر واحد
disp(t)
disp(eff)
```

## ۷. زمان‌بندی

Johnson برای دو ماشین، jobsched با قاعده‌های spt و edd و مانند آن،
و gantt متنی.

```taraz
[seq, Cmax, tbl, idle] = johnson([3 6 5 7 4], [6 2 4 3 8]);
[seq2, tbl2, metrics] = jobsched([3 1 4 2], [6 4 9 5], 'spt');
s = gantt([3 2 4]);
disp(seq)
disp(s)
```

## ۸. حمل‌ونقل، تخصیص و برنامه‌ریزی خطی و عدد صحیح

```taraz
[X, total, slack] = transport([8 6 10; 9 12 13; 14 9 16], [20 30 25], [10 35 30]);
[pairs, total2, assign] = assignment([9 2 7; 6 4 3; 5 8 1]);
x = linprog([-3; -5], [1 0; 0 2; 3 2], [4; 12; 18]);
[xi, fval, exitflag] = intprog([-3; -5], [1 2], [1 0; 0 2; 3 2], [4; 12; 18]);
disp(total)
disp(x)
```

## ۹. کنترل کیفیت آماری

```taraz
[tbl, xlim, rlim, sigma] = xbarr([10 11 9; 10 10 11; 9 10 10]);
[tbl2, pbar] = pchart([2 3 1 20], 100);
[idx, mu] = capability([8 9 10 11 12], 4, 16);
disp(xlim)
disp(idx)
```

## ۱۰. پیش‌بینی تقاضا

```taraz
[f, mae, rmse] = movavg([10 12 14 16], 2);
[f2, mae2, rmse2] = expsmooth([10 12 14 16], 0.5);
[fc, mae3, rmse3] = holt([10 12 14 16], 0.5, 0.3, 3);
disp(fc)
```

## ۱۱. قابلیت اطمینان

```taraz
[R, hazard] = wblrel(500, 1000, 2);
[m, lambda] = mtbf(10000, 8);
Rsys = sysrel([0.9 0.9 0.9], 2);   % ۲ از ۳
disp(R)
disp(Rsys)
```

## ۱۲. تصمیم‌گیری

```taraz
[ev, choice, tbl] = dectree([1 2 0 0 0], [0 1 1 2 2], [1 1 1 0.6 0.4], [0 0 30 100, -20]);
[ev2, best, evpi, eol] = emv([100, -20; 30 30], [0.6 0.4]);
[w, lambdaMax, CI, CR] = ahp([1 2 4; 0.5 1 2; 0.25 0.5 1]);
disp(ev)
disp(w)
```

## ۱۳. آمار و شبیه‌سازی

rng با بذر ثابت، شبیه‌سازی را تکرارپذیر می‌کند.

```taraz
rng(1);
[est, se, ci] = montecarlo(@(u) u.^2, 10000);
[h, p] = ttest([2.1 2.5 1.9 2.8 2.2], 2);
x = (1:5)';
[b, bint, r, rint, stats] = regress(1 + 2*x + [0.1;-0.2;0.15;-0.1;0.05], [ones(5,1) x]);
disp(est)
disp(b)
```

## ۱۴. محاسبات عددی

```taraz
d = eig([2 1; 1 2]);
vq = interp1([0 1 2], [0 1 4], 1.5);
[t, y] = ode45(@(t, y) -y, [0 1], 1);
x = fminsearch(@(x) (x(1)-1)^2 + (x(2)+2)^2, [0; 0]);
Y = fft([1 0 0 0]);
disp(vq)
disp(x)
```

## ۱۵. نمودار و خروجی

plot نمودار متنی می‌کشد و saveas خروجی SVG می‌نویسد.

```taraz
plot([1 4 9 16])
title('squares')
s = sprintf('EOQ = %.1f', eoq(10000, 50, 2));
j = jsonencode([1 2; 3 4]);
disp(s)
disp(j)
```

## ۱۶. سرعت: پروفایل و سنجش

```taraz
profile on
a = sqrt(16);
profile off
p = profile('info');
t = timeit(@() sqrt(2), 20);
disp(p.FunctionTable(1).FunctionName)
disp(t >= 0)
```

گزارش پوشش تست با `python3 coverage_report.py` ساخته می‌شود و در
`COVERAGE-fa.md` می‌نشیند؛ محک حلقه در `bench.py` است. اجرای دوبارهٔ
همان منبع از کش AST می‌گذرد و آمارش با `astcache()` دیده و با
`astcache('clear')` خالی می‌شود. فاز تجزیه‌گر بذردار در
`fuzz_parser.py` و تست تفاضلی برابر مقادیر مرجع دست‌حساب در
`differential.py` و `reference_cases.json` است.

## نمایهٔ همهٔ تابع‌ها

راهنمای هر تابع با `help نام` در خود زبان هست. نمایهٔ زیر همهٔ
تابع‌های داخلی را گروه‌بندی‌شده می‌آورد تا هیچ تابعی بی‌سند نماند.

### ماتریس و عدد

`zeros`، `ones`، `eye`، `size`، `length`، `isempty`، `sum`، `mean`، `prod`، `cumsum`، `cumprod`، `cummin`، `cummax`، `movmean`، `movsum`، `movprod`، `movmedian`، `movmin`، `movmax`، `movstd`، `movvar`، `movmad`، `isoutlier`، `filloutliers`، `rmoutliers`، `smoothdata`، `rescale`، `standardizeMissing`، `min`، `max`، `bounds`، `accumarray`، `blkdiag`، `kron`، `sqrt`، `abs`، `round`، `floor`، `ceil`، `mod`، `inv`، `det`، `sin`، `cos`، `tan`، `asin`، `acos`، `atan`، `atan2`، `sinh`، `cosh`، `tanh`، `exp`، `log`، `log2`، `log10`، `hypot`، `sign`، `complex`، `angle`، `unwrap`، `cplxpair`، `rem`، `fix`، `eps`، `realmax`، `realmin`، `flintmax`، `intmax`، `isequal`، `isequaln`، `flip`، `fliplr`، `flipud`، `rot90`، `tril`، `triu`، `linspace`، `logspace`، `isnan`، `isinf`، `isfinite`، `gcd`، `lcm`، `dot`، `cross`، `pow2`، `bitand`، `bitor`، `bitxor`، `bitcmp`، `bitget`، `bitset`، `bitshift`، `dec2bin`، `bin2dec`، `dec2hex`، `hex2dec`، `dec2base`، `base2dec`، `sind`, `cosd`, `tand`, `secd`, `cscd`, `cotd`, `asind`, `acosd`, `atand`, `atan2d`, `asecd`, `acscd`, `acotd`, `sec`, `csc`, `cot`, `asec`, `acsc`, `acot`, `coth`, `sech`, `csch`, `asinh`, `acosh`, `atanh`, `acoth`, `asech`, `acsch`, `expm1`, `log1p`, `nthroot`, `realpow`, `reallog`, `realsqrt`, `deg2rad`, `rad2deg`, `cart2pol`, `pol2cart`, `cart2sph`, `sph2cart`, `factorial`, `nchoosek`, `perms`, `primes`, `isprime`, `factor`, `gamma`, `gammaln`, `beta`, `betaln`, `erf`, `erfc`, `erfinv`, `erfcinv`, `psi`, `besselj`, `bessely`, `besseli`, `besselk`, `besselh`, `airy`, `legendre`, `betainc`, `gammainc`, `erfcx`, `ellipke`, `ellipj`, `ellipkinc`, `ellipeinc`, `expint`, `sinint`, `cosint`, `fresnelc`, `fresnels`, `dawson`, `erfi`, `betaincinv`, `gammaincinv`

### آرایهٔ چندبعدی

`reshape`، `permute`، `ipermute`، `squeeze`، `cat`، `horzcat`، `vertcat`، `repmat`، `repelem`، `circshift`، `shiftdim`، `flipdim`، `sub2ind`، `ind2sub`، `mat2cell`، `pagefun`، `ndims`، `numel`، `isscalar`، `isvector`، `ismatrix`، `isrow`، `iscolumn`

### رشته و چاپ

`disp`، `sprintf`، `fprintf`، `strcat`، `num2str`، `str2double`، `strcmp`، `strcmpi`، `lower`، `upper`، `strtrim`، `ischar`، `string`، `strings`، `isstring`، `strlength`، `contains`، `startsWith`، `endsWith`، `count`، `erase`، `replace`، `split`، `join`، `strip`، `ismissing`، `missing`، `char`، `cellstr`، `regexp`، `regexpi`، `regexprep`، `regexptranslate`، `strfind`، `strrep`، `strncmp`، `strncmpi`، `strtok`، `deblank`، `blanks`، `int2str`، `mat2str`، `str2num`، `hex2num`، `num2hex`، `sscanf`، `strsplit`، `strjoin`، `iscellstr`

### رده‌ای categorical

`categorical`، `categories`، `iscategorical`، `isordinal`، `isundefined`، `addcats`، `removecats`، `renamecats`، `reordercats`، `mergecats`، `setcats`، `countcats`، `double`

### نگاشت dictionary

`dictionary`، `entries`، `numEntries`، `lookup`، `insert`، `configureDictionary`، `isConfigured`

### tall و datastore

`gpuArray`، `existsOnGPU`، `classUnderlying`، `gpuDevice`، `gpuDeviceCount`، `wait`، `tall`، `istall`، `gather`، `preview`، `datastore`، `tabularTextDatastore`، `spreadsheetDatastore`، `readall`، `read`، `hasdata`، `reset`

### جدول

`table`، `istable`، `timetable`، `istimetable`، `retime`، `height`، `width`، `summary`، `head`، `tail`، `readtable`، `writetable`، `addvars`، `removevars`، `renamevars`، `table2array`، `array2table`، `struct2table`، `table2struct`

### تاریخ و زمان

`datetime`، `duration`، `isdatetime`، `isduration`، `NaT`، `years`، `days`، `hours`، `minutes`، `seconds`، `milliseconds`، `year`، `month`، `day`، `hour`، `minute`، `second`، `weekday`

### منطقی و ماسک

`logical`، `islogical`، `any`، `all`، `and`، `or`، `xor`، `not`، `nnz`، `true`، `false`

### مجموعه

`unique`، `union`، `intersect`، `setdiff`، `setxor`، `uniquetol`، `ismembertol`

### مرتب‌سازی و جست‌وجو

`sort`، `sortrows`، `find`، `ismember`، `issorted`، `issortedrows`، `mink`، `maxk`، `topkrows`

### جبر خطی

`eig`، `eigs`، `svd`، `svds`، `sparse`، `issparse`، `full`، `nzmax`، `nonzeros`، `speye`، `sprand`، `sprandn`، `spdiags`، `pcg`، `gmres`، `bicgstab`، `qr`، `lu`، `chol`، `norm`، `rank`، `pinv`، `cond`، `diag`، `trace`، `expm`، `logm`، `sqrtm`، `funm`، `linsolve`، `lsqminnorm`، `mldivide`، `mrdivide`، `hilb`، `invhilb`، `rosser`، `wilkinson`، `peaks`، `hist`، `histc`، `rat`، `rats`، `wrapToPi`، `wrapTo2Pi`، `wrapTo180`، `wrapTo360`، `pagemldivide`، `pagemrdivide`، `real`، `imag`، `conj`، `isreal`

### درون‌یابی و برازش

`interp1`، `interp2`، `griddata`، `scatteredInterpolant`، `griddedInterpolant`، `meshgrid`، `ndgrid`، `polyfit`، `polyval`، `polyder`، `polyint`، `roots`، `poly`، `deconv`، `residue`، `spline`، `csape`، `pchip`، `ppval`، `mkpp`، `unmkpp`، `fnval`، `fnder`، `chebfun`، `chebfit`، `chebval`، `chebpol`

### حساب عددی

`diff`، `gradient`، `trapz`، `cumtrapz`، `quad`، `integral`، `integral2`، `quad2d`، `dblquad`، `integral3`، `quad3d`، `fzero`، `fsolve`، `fminsearch`، `fminbnd`، `fmincon`، `quadprog`، `lsqlin`، `lsqnonneg`، `nnls`، `kalman`، `kalmansmooth`، `lsqnonlin`، `lsqcurvefit`، `ga`، `gamultiobj`، `simulannealbnd`، `gaoptimset`، `saoptimset`، `optimset`، `ode45`، `ode23`، `ode15s`، `ode23s`، `ode23t`، `ode23tb`، `dde23`، `ddeset`، `pdepe`، `ellipticpde`، `odeset`، `deval`، `bvp4c`، `bvpinit`، `bvpset`

### سیگنال و FFT

`fft`، `ifft`، `fft2`، `ifft2`، `fftn`، `ifftn`، `fftshift`، `ifftshift`، `conv`، `filter`، `nextpow2`، `fir1`، `butter`، `freqz`، `freqspace`، `dftmtx`، `detrend`، `ischange`، `hampel`، `medfilt1`، `sgolay`، `sgolayfilt`، `chirp`، `square`، `sawtooth`، `gauspuls`، `rectpuls`، `tripuls`، `pulstran`، `upsample`، `downsample`، `resample`، `filtfilt`، `filter2`، `dct`، `idct`، `goertzel`، `czt`، `autocorr`، `parcorr`، `crosscorr`، `convn`، `cconv`، `findpeaks`، `islocalmax`، `islocalmin`، `islocalextrema`، `hamming`، `hann`، `blackman`، `bartlett`، `triang`، `rectwin`، `gausswin`، `tukeywin`، `kaiser`، `bohmanwin`، `flattopwin`، `nuttallwin`، `blackmanharris`، `barthannwin`، `window`، `grpdelay`، `phasez`، `impz`، `stepz`، `freqs`، `tf2zp`، `zp2tf`، `tf2ss`، `ss2tf`، `bilinear`، `residuez`، `cheby2`، `zp2sos`، `tf2sos`، `sos2tf`، `sos2zp`، `zp2ss`، `sos2ss`، `ss2sos`، `cheb2ord`، `besself`، `firls`، `firpm`، `firpmord`، `fir2`، `kaiserord`، `chebwin`، `mag2db`، `db2mag`، `pow2db`، `db2pow`، `aryule`، `arburg`، `arcov`، `armcov`، `pburg`، `pcov`، `pmcov`، `rssq`، `rms`، `peak2peak`، `peak2rms`، `bandpower`، `obw`، `powerbw`، `meanfreq`، `medfreq`، `snr`، `thd`، `sinad`، `sfdr`، `toi`، `enbw`، `statelevels`، `midcross`، `risetime`، `falltime`، `slewrate`، `pulsewidth`، `pulseperiod`، `pulsesep`، `dutycycle`، `filtord`، `filternorm`، `isfir`، `isminphase`، `ismaxphase`، `isallpass`، `islinphase`، `firtype`، `finddelay`، `alignsignals`، `dtw`، `edr`، `findsignal`، `ac2poly`، `ac2rc`، `poly2rc`، `rc2poly`، `poly2ac`، `rc2ac`، `rc2lar`، `lar2rc`، `rc2is`، `is2rc`، `poly2lsf`، `lsf2poly`، `cceps`، `icceps`، `rceps`، `dct2`، `idct2`، `dctmtx`، `fwht`، `ifwht`، `pwelch`، `periodogram`، `spectrogram`، `dwt`، `idwt`، `wfilters`، `ss`، `zpk`، `pid`، `feedback`، `series`، `parallel`، `pole`، `zero`، `freqresp`، `evalfr`، `frd`، `getPeakGain`، `allmargin`، `sigma`، `minreal`، `gensig`، `ssdata`، `tfdata`، `zpkdata`، `frdata`، `isct`، `isdt`، `isproper`، `tzero`، `balreal`، `hsvd`، `modred`، `xelim`، `balred`، `stabsep`، `augstate`، `append`، `canon`، `ss2zp`، `d2d`، `modsep`، `freqsep`، `sminreal`، `issiso`، `order`، `lqry`، `lqrd`، `lqi`، `reg`، `lqe`، `ctrbf`، `obsvf`، `lyapchol`، `esort`، `dsort`، `lsiminfo`، `covar`، `hinfnorm`، `l2gain`، `pade`، `getDelayMargin`، `sinc`، `diric`، `gmonopuls`، `buffer`، `uencode`، `udecode`، `compand`، `quantiz`، `ammod`، `amdemod`، `ssbmod`، `ssbdemod`، `fmmod`، `fmdemod`، `pmmod`، `pmdemod`، `pammod`، `pamdemod`، `pskmod`، `pskdemod`، `qammod`، `qamdemod`، `bi2de`، `de2bi`، `genqammod`، `genqamdemod`، `dpskmod`، `dpskdemod`، `awgn`، `biterr`، `symerr`، `convertSNR`، `poly2trellis`، `istrellis`، `convenc`، `vitdec`، `hammgen`، `cyclpoly`، `cyclgen`، `gen2par`، `syndtable`، `gfweight`، `encode`، `decode`، `intrlv`، `deintrlv`، `matintrlv`، `matdeintrlv`، `randintrlv`، `randdeintrlv`، `convintrlv`، `convdeintrlv`، `helintrlv`، `heldeintrlv`، `qfunc`، `qfuncinv`، `berawgn`، `berfading`، `berconfint`، `fskmod`، `fskdemod`، `mskmod`، `mskdemod`، `ofdmmod`، `ofdmdemod`، `apskmod`، `apskdemod`

### پردازش تصویر

`imread`، `imwrite`، `imfilter`، `rgb2gray`, `rgb2hsv`, `hsv2rgb`, `rgb2ycbcr`, `ycbcr2rgb`, `ind2rgb`, `mat2gray`, `im2double`, `im2uint8`, `graythresh`, `imbinarize`, `immse`, `psnr`, `strel`, `getnhood`, `imerode`, `imdilate`, `imopen`, `imclose`, `imtophat`, `imbothat`, `imfill`, `imclearborder`, `bwperim`, `bwareaopen`, `imregionalmax`, `imregionalmin`, `bwdist`, `bweuler`, `bwlabeln`, `bwconvhull`, `bwpropfilt`, `bwselect`, `labelmatrix`, `imreconstruct`, `imhmax`, `imhmin`, `imextendedmax`, `imextendedmin`, `imadd`, `imsubtract`, `immultiply`, `imdivide`, `imabsdiff`, `imlincomb`, `imcomplement`, `im2bw`, `stretchlim`, `bwareafilt`, `imcrop`, `imtranslate`, `imnoise`, `wiener2`, `entropy`, `stdfilt`, `rangefilt`, `imboxfilt`, `im2gray`, `gray2ind`, `ind2gray`, `label2rgb`, `rgb2lab`, `lab2rgb`, `rgb2xyz`, `xyz2rgb`, `rgb2ntsc`, `ntsc2rgb`, `rgb2ind`, `whitepoint`, `im2uint16`, `im2int16`, `im2single`, `im2logical`, `multithresh`, `imquantize`, `padarray`, `im2col`, `col2im`, `blockproc`, `nlfilter`, `colfilt`, `bestblk`, `watershed`, `imimposemin`, `bwboundaries`, `bwarea`, `bwskel`, `bwdistgeodesic`, `bwlookup`, `makelut`, `applylut`, `conndef`, `offsetstrel`, `bwfill`, `affine2d`, `projective2d`, `imref2d`, `imwarp`, `fitgeotrans`, `transformPointsForward`, `transformPointsInverse`, `invert`, `outputLimits`, `intrinsicToWorld`, `worldToIntrinsic`, `maketform`, `tformfwd`, `tforminv`, `imtransform`, `imgradientxy`, `entropyfilt`, `ordfilt2`, `modefilt`, `integralImage`, `integralBoxFilter`, `imguidedfilter`, `imbilatfilt`, `imdiffusefilt`, `imhistmatch`, `adaptthresh`, `deconvlucy`, `deconvwnr`, `deconvreg`, `edgetaper`, `psf2otf`, `otf2psf`, `hough`, `houghpeaks`, `houghlines`, `imfindcircles`, `corner`, `detectHarrisFeatures`, `detectMinEigenFeatures`, `detectFASTFeatures`, `extractFeatures`, `matchFeatures`

### آمار و احتمال

`rng`، `rand`، `randn`، `randi`، `randperm`، `normpdf`، `normcdf`، `norminv`، `normrnd`، `poisspdf`، `poisscdf`، `poissinv`، `poissrnd`، `exppdf`، `expcdf`، `expinv`، `exprnd`، `unifpdf`، `unifcdf`، `unifinv`، `unifrnd`، `tpdf`، `tcdf`، `tinv`، `chi2pdf`، `chi2cdf`، `chi2inv`، `ttest`، `ttest2`، `chi2gof`، `crosstab`، `fpdf`، `fcdf`، `finv`، `regress`، `ridge`، `lasso`، `factoran`، `rotatefactors`، `fitlme`، `multcompare`، `kmfit`، `coxphfit`، `fitlm`، `glmfit`، `fitglm`، `glmval`، `kmeans`، `pdist`، `pdist2`، `squareform`، `linkage`، `cluster`، `dendrogram`، `cophenet`، `pca`، `pcacov`، `pcares`، `classify`، `knnsearch`، `fitcknn`، `fitctree`، `mvnrnd`، `mvnpdf`، `mvncdf`، `copularnd`، `copulapdf`، `copulacdf`، `copulafit`، `copulastat`، `hotellingt2`، `t2chart`، `mewma`، `predict`، `anova1`، `anova2`، `anovan`، `fullfact`، `ff2n`، `ccdesign`، `bbdesign`، `rsmfit`، `rsmpredict`، `steepest`، `montecarlo`، `bootstrp`، `lhsdesign`، `std`، `var`، `median`، `mode`، `prctile`، `quantile`، `iqr`، `skewness`، `kurtosis`، `range`، `mad`، `geomean`، `harmmean`، `trimmean`، `zscore`، `moment`، `cov`، `corrcoef`، `corr`، `binopdf`، `binocdf`، `binoinv`، `binornd`، `geopdf`، `geocdf`، `geoinv`، `geornd`، `hygepdf`، `hygecdf`، `hygeinv`، `hygernd`، `betapdf`، `betacdf`، `betainv`، `betarnd`، `gampdf`، `gamcdf`، `gaminv`، `gamrnd`، `lognpdf`، `logncdf`، `logninv`، `lognrnd`، `wblpdf`، `wblcdf`، `wblinv`، `wblrnd`، `signrank`، `ranksum`، `kruskalwallis`، `fitdist`، `normfit`، `expfit`، `poissfit`، `unifit`، `gamfit`، `betafit`، `lognfit`، `binofit`، `mle`، `raylpdf`، `raylcdf`، `raylinv`، `raylrnd`، `raylfit`، `evpdf`، `evcdf`، `evinv`، `evrnd`، `evfit`، `gevpdf`، `gevcdf`، `gevinv`، `gevrnd`، `gppdf`، `gpcdf`، `gpinv`، `gprnd`، `gpfit`، `nctpdf`، `nctcdf`، `nctinv`، `nctrnd`، `ncfpdf`، `ncfcdf`، `ncfinv`، `ncfrnd`، `ncx2pdf`، `ncx2cdf`، `ncx2inv`، `ncx2rnd`، `nbinpdf`، `nbincdf`، `nbininv`، `nbinrnd`، `unidpdf`، `unidcdf`، `unidinv`، `unidrnd`، `mnpdf`، `mnrnd`، `frnd`، `vartest`، `vartest2`، `vartestn`، `signtest`، `runstest`، `lillietest`، `friedman`، `fishertest`، `ztest`، `lbqtest`، `tabulate`، `grp2idx`، `dummyvar`، `grpstats`، `ecdf`، `bootci`، `jackknife`، `mahal`، `manova1`، `kmedoids`، `cmdscale`، `procrustes`، `clusterdata`، `qqplot`، `acf`، `pacf`، `arima`، `dtmc`، `asymptotics`، `simulate`، `isergodic`، `mfpt`

### سلول‌آرایه

`cell`، `iscell`، `cellfun`، `cell2mat`، `num2cell`

### ساختار

`struct`، `isstruct`، `fieldnames`، `isfield`، `rmfield`، `orderfields`، `structfun`، `getfield`، `setfield`، `struct2cell`، `cell2struct`، `deal`

### نگاشت containers.Map

`keys`، `values`، `isKey`، `remove`

### کلاس و شیء

`isa`، `class`، `isobject`، `properties`، `methods`، `isprop`، `ismethod`، `enumeration`، `addlistener`، `notify`، `copy`، `onCleanup`، `clear`، `clearvars`، `builtin`

### تابع

`help`، `nargin`، `nargout`، `arrayfun`، `bsxfun`، `plus`، `minus`، `uminus`، `uplus`، `times`، `rdivide`، `ldivide`، `mtimes`، `mpower`، `power`، `eq`، `ne`، `lt`، `le`، `gt`، `ge`، `transpose`، `ctranspose`، `colon`

### خطا و هشدار

`error`، `warning`، `MException`، `rethrow`، `lastwarn`، `lasterror`، `assert`

### جعبه‌ابزار مهندسی صنایع

`eoq`، `eoqshort`، `eoqjoint`، `elsp`، `jobshop`، `slinebal`، `multiechelon`، `dynprice`، `bcmp`، `phm`، `phmpolicy`، `facloc`، `agentsim`، `newsvendor`، `rop`، `epq`، `mm1`، `mmc`، `mg1`، `mmck`، `erlangb`، `erlangc`، `jackson`، `linprog`، `cpm`، `pert`، `mrp`، `rccp`، `crp`، `linebal`، `takt`، `johnson`، `jobsched`، `gantt`، `transport`، `assignment`، `intprog`، `intlinprog`، `desqueue`، `dijkstra`، `floyd`، `dynprog`، `knapsack`، `maxflow`، `mst`، `tsp`، `rcpsp`، `pmedian`، `weber`، `priqueue`، `vacqueue`، `agerep`، `grouprep`، `sspolicy`، `periodicrev`، `robustopt`، `prodplan`، `vrp`، `qap`، `flowshop`، `ulinebal`، `gordonnewell`، `relnet`، `fmea`، `fta`، `dea`، `revmgmt`، `overbook`، `dectree`، `emv`، `ahp`، `movavg`، `expsmooth`، `xbarr`، `wblfit`، `wblrel`، `mtbf`، `avail`، `sysrel`، `pchart`، `npchart`، `cchart`، `uchart`، `capability`، `pareto`، `histogram`، `histcounts`، `mcapability`، `dpmo`، `sigmalevel`، `holt`، `holtwinters`، `trendfc`، `seasidx`

### نمودار متنی

`plot`، `figure`، `gcf`، `close`، `subplot`، `legend`، `sgtitle`، `title`، `xlabel`، `ylabel`، `hold`، `grid`، `clf`، `drawnow`، `saveas`، `exportgraphics`، `print`، `openfig`، `savefig`

### رابط کاربری متنی

`uifigure`، `uibutton`، `uilabel`، `uieditfield`، `uislider`، `uidropdown`، `uicheckbox`، `uitextarea`، `uishow`، `uiclick`، `uichange`، `isvalid`

### فایل و زمان

`readmatrix`، `writematrix`، `readcell`، `writecell`، `jsonencode`، `jsondecode`، `xmlread`، `xmlwrite`، `readstruct`، `writestruct`، `yamlencode`، `yamldecode`، `webread`، `webwrite`، `weboptions`، `fopen`، `fclose`، `fgetl`، `fgets`، `feof`، `frewind`، `ftell`، `fseek`، `fread`، `fwrite`، `dir`، `ls`، `pwd`، `cd`، `mkdir`، `rmdir`، `delete`، `exist`، `fileparts`، `fullfile`، `filesep`، `pathsep`، `tempdir`، `tempname`، `getenv`، `now`، `date`، `clock`، `datestr`، `datenum`، `datevec`، `pause`، `run`، `eval`، `addpath`، `rmpath`، `path`، `which`، `mlxcode`

### سرعت و پروفایل

`tic`، `toc`، `profile`، `timeit`، `version`، `publish`، `profileflame`، `astcache`


### فضای کاری و اشکال‌زدایی

`save`، `load`، `whos`، `diary`، `echo`، `format`، `dbstop`، `dbclear`، `dbstatus`، `dbstack`، `dbcont`، `dbstep`، `dbquit`، `keyboard`

### تست واحد

`runtests`، `assertSuccess`

### توابع افزونهٔ کمپین و هستهٔ تازه

`abcclass`، `acker`، `agereplace`، `aggplan`، `alphacheck`، `audioinfo`، `audioread`، `audiowrite`
`balance`، `base64decode`، `base64encode`، `binpack`، `blackscholes`، `bode`، `bondprice`، `busdate`
`busday`، `butter2`، `canoncorr`، `care`، `centrality`، `cheby1`، `clsp`، `conncomp`
`conv2`، `convhull`، `crc32`، `cronnext`، `csaps`، `csvsummary`، `dare`، `deabcc`
`deaccr`، `delaunay`، `discretize`، `dlyap`، `doe2k`، `echelon`، `filehash`، `flowshopcds`
`flowshopneh`، `forecastsel`، `freqz2`، `fspecial`، `gallery`، `garch`، `garchfc`، `garchforecast`
`gauss2d`، `geodest`، `geodist`، `glmfit2`، `graphcolor`، `groupsummary`، `hadamard`، `hess`
`hmmdecode`، `hmmtrain`، `hmmviterbi`، `hotelling`، `hungarian2`، `ilu`، `imgradient`، `impulse`
`imresize`، `imrotate`، `inspopt`، `integral2d`، `irr`، `isbusday`، `jsonpath`، `kmcurve`
`kmeans2`، `knap01`، `kstest`، `kstest2`، `levenshtein`، `logrank`، `lpsens`، `lqr`
`lscov`، `lsim`، `lyap`، `magic`، `margin`، `maxflow2`، `mcint`، `md5`
`minspantree`، `mstkruskal`، `multiobj`، `neareststr`، `nlinfit`، `nlparci`، `npv`، `nyquist`
`otsuthresh`، `pagerank`، `particlefilter`، `pascal`، `pca2`، `place`، `polyarea`، `polycentroid`
`polycompanion`، `polycontains`، `polyfromroots`، `polyintersect`، `polyperimeter`، `polyroots`، `polyshape`، `polyunion`
`portopt`، `prioqueue`، `projectcrash`، `pwelch2`، `queuenet2`، `rcpspsched`، `relblock`، `riskvar`
`robustfit`، `rsf2csf`، `rsm`، `rtsmooth`، `schedpm`، `schur`، `seasinv`، `semvercmp`
`semverparse`، `semvervalid`، `setcover`، `sha1`، `sha256`، `shortestpath`، `silhouette`، `simopt`
`sixsigma`، `snratio`، `spcrule`، `spectrogram2`، `spsolve`، `stepinfo`، `stepwise`، `struct2xml`
`sunpos`، `svdimg`، `taguchi`، `taguchieffects`، `tar`، `textstats`، `tf`، `timer`
`timerdelete`، `timerrun`، `timerstart`، `timerstatus`، `timerstop`، `tobit`، `toolboxinfo`، `toposort`
`tsp2opt`، `unitconv`، `untar`، `unzip`، `urldecode`، `urlencode`، `voronoi`، `voronoin`
`vrpsavings`، `vrptw`، `wavedec`، `waverec`، `webfetch`، `webpost`، `xcorr`، `xirr`
`xml2struct`، `yamlread`، `yamlwrite`، `zip`

### افزونه‌های کمپین دوم (فازهای ۲۷۱ تا ۳۷۰)

`adapthisteq`، `adtest`، `articulationpoints`، `assemblyline`، `astarpath`، `bandwidth`، `biconnectedcomponents`، `bicubicresize`
`bintprog`، `blsdelta`، `blsgamma`، `blsprice`، `blsrho`، `blstheta`، `blsvega`، `boruvka`
`bridges`، `busdaycount`، `buttord`، `bwconncomp`، `bwlabel`، `c2d`، `cheb1ord`، `cholupdate`
`circumcenter`، `clusterGMM`، `compan`، `condeig`، `confusionmat`، `convhulln`، `coxph`، `cpsd`
`crossval`، `ctrb`، `cvTest`، `cvTraining`، `cvpartition`، `d2c`، `daglongestpath`، `damp`
`dbscan`، `dcgain`، `deasbm`، `decimate`، `delaunayTriangulation`، `delayinspect`، `disjointPaths`، `distancecorr`
`dlqr`، `edge`، `ellip`، `ellipord`، `emsrb`، `envelope`، `eomdate`، `estim`
`extractAfter`، `extractBefore`، `extractBetween`، `facilityloc`، `fairshare`، `fitcdiscr`، `fitcensemble`، `fitcgp`
`fitcnb`، `fitcsvm`، `fitgmdist`، `fitnet`، `fitrlinear`، `fitrtree`، `flowshopexact`، `floydwarshall`
`fminimax`، `fminunc`، `gevfit`، `gjrgarch`، `gmmfit`، `gomoryHu`، `gram`، `groupcounts`
`gsvd`، `gunzip`، `gzip`، `hankel`، `harmonicCentrality`، `hdbscan`، `hilbert`، `histcounts2`
`histeq`، `hits`، `hmac`، `ichol`، `imadjust`، `imgaussfilt`، `imhist`، `impvol`
`imsharpen`، `inconvexhull`، `initial`، `innerjoin`، `inpolygon`، `insertAfter`، `insertBefore`، `invfreqz`
`isdag`، `isstable`، `jbtest`، `kalmanfilter`، `kalmd`، `kaplanmeier`، `katzCentrality`، `kernelpca`
`kshortestpaths`، `lanczosresize`، `lassoglm`، `levinson`، `lpc`، `lqg`، `lsqr`، `maxsharpe`
`maxspantree`، `mcusum`، `medfilt2`، `metropolis`، `mfcc`، `minboundcircle`، `minvar`، `mirr`
`mnrfit`، `mscohere`، `mvaclosed`، `nichols`، `null`، `obsv`، `ordeig`، `ordschur`، `orth`، `outerjoin`
`pad`، `paretofront`، `partialcorr`، `particleswarm`، `patternsearch`، `payback`، `pbkdf2`، `pdfGMM`
`perfcurve`، `pidtune`، `pivot`، `pointLocation`، `polyeig`، `posteriorGMM`، `predictDiscr`، `predictEnsemble`
`predictGP`، `predictNB`، `predictNet`، `predictRTree`، `predictSVM`، `preemptqueue`، `pyulear`، `pzmap`
`qrupdate`، `quadgk`، `qz`، `rcond`، `reachability`، `redundalloc`، `regionprops`، `reverse`، `riskparity`، `rlocus`
`robustdesign`، `secondmst`، `sha512`، `sosfilt`، `spectralcluster`، `step`، `stft`، `stoerWagner`
`subspace`، `symrcm`، `sysbandwidth`، `toeplitz`، `triangulatePolygon`، `tsne`، `upfirdn`، `vander`
`varmodel`، `voronoiDiagram`، `vrpcw`، `wagnerwhitin`، `xcov`، `xnpv`، `yearfrac`

### افزونه‌های کمپین سوم (فازهای ۳۷۱ تا ۴۷۰)

`abc`، `adaptivecontrol`، `adftest`، `airportsim`، `archtest`، `backstepping`، `basinhopping`، `bat`
`bayesfactor`، `bayeslinreg`، `bayeslogreg`، `boundarylayer`، `burgers`، `bvpcoll`، `callcenter`، `changepoint`
`cmaes`، `cuckoo`، `dcc`، `ddesd`، `delaydde`، `desim`، `differentialevolution`، `dirichletprocess`
`distillation`، `dualannealing`، `egarch`، `epidemicsim`، `eventtriggered`، `factorysim`، `faulttolerant`، `fdmlaplace`
`fem1d`، `fem2d`، `firefly`، `fracode`، `fuzzycontrol`، `gain_scheduling`، `gibbs`، `gpReg`
`grasp`، `greywolf`، `harmonysearch`، `heat2d`، `heatexchanger`، `hinfsyn`، `hmc`، `hospitalsim`
`hwforecast`، `internalmodel`، `inventorysim`، `johansen`، `kalmansmoother`، `kpsstest`، `lmi`، `maintsim`
`mpc`، `musyn`، `neuralcontrol`، `nsga2`، `nuts`، `ode15i`، `ode45ev`، `odebdf`
`orbit`، `particlefilter2`، `pdepe2`، `pipeflow`، `ports_sim`، `postpred`، `productionsim`، `prophetlike`
`pumpcurve`، `reactorcstr`، `repetitivecontrol`، `rosenbrock23`، `sde`، `servicesim`، `shgo`، `simopt2`
`slice`، `slidingmode`، `smc`، `smithpredictor`، `spectralgranger`، `spectralmethod`، `statespace`، `stiffchem`
`structuralts`، `supplychainsim`، `tabusearch`، `tgarch`، `theta`، `trafficsim`، `vb`، `vecm`
`vns`، `warehoussim`، `wave1d`، `waveletdenoise`، `whale`

### افزونه‌های کمپین چهارم (فازهای ۴۷۱ تا ۵۷۰)

`acceleratedlife`، `acceptsampling`، `activitycost`، `aggregateplan`، `ahp2`، `airlinesched`، `aps`، `auction`
`bargaining`، `base_stock`، `batchsched`، `benefitcost`، `blockingflow`، `bom2`، `breakeven`، `burnin`
`capability2`، `coldchain`، `consignment`، `costaccounting`، `coursetimetabling`، `crossdock`، `crp2`، `cusum2`
`decisiontree`، `demandforecast`، `depreciation`، `doe_full`، `dropship`، `electre`، `ergonomics`، `ewma2`
`examtimetabling`، `facilitylayout`، `faulttree`، `fluidqueue`، `fmea2`، `gametheory`، `greenlogistics`، `heavytailed`
`hubspoke`، `humanerror`، `irr2`، `jobcost`، `jobshop2`، `kanban`، `leanflow`، `lighting`
`linebalance2`، `lossnetwork`، `maintenancewindow`، `markovreliability`، `materialhandling`، `milk_run`، `mixturedesign`، `mpnewsvendor`
`mrp2`، `msastudy`، `noiseexposure`، `nowait`، `npv2`، `nurserostering`، `oc_curve`، `oee`
`openshop`، `parallelmachine`، `perishable`، `phm2`، `polling`، `posture`، `procurement`، `promethee`
`qfd`، `queueingexact`، `reentrant`، `replacement`، `retrial`، `returns`، `robustparam`، `routings`
`rqpolicy`، `rsm2`، `safetyrisk`، `singlemachine`، `sixsigma2`، `smed`، `spareparts`، `spccharts`
`splitplot`، `sportssched`، `tandemqueue`، `timestudy`، `topsis`، `vacationqueue`، `valueengineering`، `vendor_managed`
`vikor`، `warranty`، `weibullfit`، `work_sampling`، `workforce`

### افزونه‌های کمپین پنجم (فازهای ۵۷۱ تا ۶۷۰)

`addCause`، `aes`، `assertEqual`، `audioio`، `benchmark`، `blockchain`، `boxplot`، `breakpointList`
`calconvert`، `callGraph`، `callStackInfo`، `categorical2`، `cellstr2`، `classGraph`، `classInfo`، `clearAllMemoizedCaches`
`clearGlobals`، `clearListeners`، `clearPersistent`، `climateidx`، `closureInfo`، `codegenInfo`، `composeFunction`، `contourdata`
`counterCall`، `database`، `datetime2`، `debugInfo`، `deepCopy`، `diffiehellman`، `digitalsign`، `discretize2`
`duration2`، `ecc`، `enumFromName`، `enumFromOrdinal`، `enumFromValue`، `enumInfo`، `enumMember`، `enumNames`
`enumOrdinal`، `enumValues`، `errorInfo`، `events`، `excelio`، `exceptionChain`، `feval`، `fillmissing`
`flipFunction`، `func2str`، `functionCoverage`، `functions`، `generateC`، `getGlobal`، `getPersistent`، `getReport`
`gispoints`، `globalVars`، `groupsummary2`، `handleId`، `hashchain`، `hdf5`، `heatmapdata`، `histogram2`
`homomorphic`، `hotspots`، `imageio`، `importList`، `isClosure`، `isGlobal`، `isHandleClass`، `isenum`
`jsonencode2`، `jwt`، `languagedetect`، `listenerCount`، `listeners`، `makeCounter`، `mapproj`، `matfile`
`memoize`، `memoizeInfo`، `memoizedCall`، `merkle`، `metaClass`، `metaEvent`، `metaMethod`، `metaProperty`
`methodInfo`، `mustBeA`، `mustBeFinite`، `mustBeGreaterThan`، `mustBeGreaterThanOrEqual`، `mustBeInRange`، `mustBeInteger`، `mustBeLessThan`
`mustBeLessThanOrEqual`، `mustBeMember`، `mustBeNegative`، `mustBeNonNan`، `mustBeNonempty`، `mustBeNonmissing`، `mustBeNonnegative`، `mustBeNonpositive`
`mustBeNonzero`، `mustBeNumeric`، `mustBeNumericOrLogical`، `mustBePositive`، `mustBeReal`، `mustBeScalarOrEmpty`، `mustBeText`، `mustBeTextScalar`
`mustBeVector`، `narginchk`، `nargoutchk`، `ner`، `normalize`، `objectGraph`، `packageList`، `packageMembers`
`packageOf`، `parallelcoords`، `parquet`، `partialApply`، `passwordhash`، `persistentInfo`، `persistentVars`، `pivot_table`
`planetpos`، `plotdata`، `polarplot`، `pos_tagger`، `profileReport`، `propertyInfo`، `propertyTest`، `qualifiedName`
`quiverdata`، `radarplot`، `readability`، `readmatrix2`، `readtable2`، `regex2`، `resolveName`، `revgeocode`
`rmmissing`، `roadroute`، `rsa`، `sameHandle`، `sankey`، `scsrunoff`، `seisstats`، `sentiment`
`setGlobal`، `setListenersEnabled`، `setPersistent`، `setSharedVariable`، `shamir`، `sharedVariables`، `spellcheck`، `stemmer`
`str2func`، `streamplot`، `stringarray`، `stringdist`، `structfun2`، `summarizer`، `superclasses`، `surfacedata`
`synchronize`، `tablejoin`، `ternaryplot`، `testReport`، `textclass`، `tfidf`، `throwAsCaller`، `timetable2`
`tls_handshake`، `tokenize`، `topicmodel`، `totp`، `traceCalls`، `treemap`، `tryCatch`، `validateattributes`
`verifyClass`، `verifyEmpty`، `verifyEqual`، `verifyError`، `verifyFalse`، `verifyGreaterThan`، `verifyGreaterThanOrEqualTo`، `verifyLength`
`verifyLessThan`، `verifyLessThanOrEqualTo`، `verifyNotEmpty`، `verifySize`، `verifySubstring`، `verifyTrue`، `videoio`، `violinplot`
`webapi`، `word2vec`، `writetable2`، `wxindices`، `xmlread2`، `yaml2`، `zeroknowledge`


## نمایهٔ توابع کمپین ششم (۶۷۱ تا ۷۷۰)

`actorcritic`، `anomaly2`، `attention2`، `audioclass`، `autoencoder`، `automl`، `bandit`، `bayesopt`، `beamforming`، `bertlike`، `bloomfilter`، `btree`، `cachepolicy`، `chirplet`، `cnn`، `compressed_sensing`، `consistenthash`، `countmin`، `crdt`، `dictionarylearn`، `diffusion`، `dqn`، `drone`، `echo_cancel`، `emd`، `entanglement`، `errorcorrection`، `facerecog`، `featureeng`، `formation`، `fractionalft`، `gait`، `gptlike`، `graphsignal`، `graspplan`، `grover`، `gru`، `hammingcode`، `hilbert2`، `humanoid`، `hyperloglog`، `hyperparam`، `imbalanced`، `inversekin`، `kalmanrobot`، `kinematics`، `lsm`، `lstm`، `mapreduce`، `matrixfactor`، `mcts`، `motionplan`، `musicgen`، `nmf`، `noisereduce`، `objecttrack`، `opticalflow`، `pathplan`، `paxos`، `pidrobot`، `pointcloud`، `policygradient`، `ppo`، `qaoa`، `qft`، `qlearning`، `quantumgate`، `raft`، `recommender`، `reedsolomon`، `resnet`، `rnn`، `robustpca`، `sketching`، `slam`، `slamrobot`، `softrobot`، `sonar`، `spark_like`، `sparsecoding`، `speakerid`، `speechrecog`، `stereovision`، `streamproc`، `synchrosqueeze`، `teleop`، `teleportation`، `tensordecomp`، `transformer`، `unet`، `vae`، `vectorclock`، `vmd`، `vqe`، `wavelet2`، `yololike`

`gan`، `ica`، `radar`، `shor`، `swarm`


## نمایهٔ توابع کمپین هفتم (۷۷۱ تا ۸۷۰)

`accessibility`، `adjustedwinner`، `alonsoland`، `apt`، `ardl`، `asianopt`، `auctionformats`، `barrieropt`، `batteryarbitrage`، `bedqueue`، `berthcap`، `binomopt`، `binpack2`، `bkfilter`، `bondduration`، `bracket`، `capm`، `carbonfootprint`، `chessengine`، `cir`، `congestionprice`، `dcopf`، `degreedays`، `did`، `doseresponse`، `draftopt`، `economicdispatch`، `efffrontier`، `elorating`، `emissionstrading`، `englegranger`، `envyfree`، `farrington`، `freightmode`، `frequencyresponse`، `garch11`، `gaussplume`، `glicko2`، `gmm`، `grangercausality`، `greeks`، `hardycross`، `heckman`، `hpfilter`، `hydroreservoir`، `impliedvol`، `inequality`، `iv2sls`، `jointcost`، `knapsackmd`، `lca`، `leaguetable`، `leontief`، `lifetable`، `logit`، `logitroute`، `lwrflow`، `markovcea`، `maze`، `mcoption`، `mertoncredit`، `metaanalysis`، `minimaxregret`، `mixednash`، `multiknapsack`، `nelsonsiegel`، `nowcast`، `panel`، `parkingqueue`، `phillipscurve`، `pk1comp`، `pk2comp`، `plusminus`، `poissongoals`، `pokerequity`، `powerflow`، `probit`، `puzzle15`، `qalyicer`، `r0est`، `rbc`، `rdd`، `renewableforecast`، `rocdiag`، `roundrobin`، `runwaycap`، `seirsim`، `shapleyvalue`، `sirsim`، `solarpv`، `solow`، `stablematching`، `sudoku`، `synthcontrol`، `taxishare`، `taylorrule`، `tdshortest`، `tobithet`، `transitfreq`، `trialpower`، `tripgravity`، `trueskill`، `tsp3opt`، `unitcommitment`، `vaccinopt`، `varcvar`، `varselect`، `vasicek`، `voting`، `vrpgensavings`، `wastewater`، `webstersignal`، `windturbine`


## نمایهٔ توابع کمپین هشتم (۸۷۱ تا ۹۷۰)

`abac`، `abstractinterp`، `actormodel`، `apistability`، `asyncfutures`، `auditchain`، `automemo`، `automemoClear`، `automemoInfo`، `balloon`، `benchPrecise`، `blockmatmul`، `bottleneck`، `boundarygen`، `bplustree`، `branchcov`، `bytecodevm`، `capsec`، `changeloggen`، `chaostest`، `chunkmap`، `circuitbreaker`، `constfold`، `contractcheck`، `covfuzz`، `cspchannel`، `ctlcheck`، `cuckoohash`، `dataflow`، `deadcode`، `deprecations`، `dfaminimize`، `difftest`، `doccoverage`، `doclint`، `elgamal`، `enreference`، `errcatalog`، `examplegallery`، `exprjit`، `fenwick2d`، `fenwicktree`، `fibonacciheap`، `fuzzyhelp`، `gengc`، `goldenmaster`، `hindleymilner`، `inlineopt`، `insnsched`، `installscriptgen`، `invinfer`، `jwtrs256`، `lazyEval`، `lazyOp`، `lazyarray`، `lexgen`، `loadtest`، `lockfreequeue`، `loopfusion`، `lrparse`، `markandsweep`، `matlabcompat`، `mempool`، `memprofile`، `migrationlint`، `muttest`، `pairingheap`، `parallelreduce`، `parallelsort`، `parsercomb`، `persistentunionfind`، `persistentvector`، `pipelineproc`، `prattparse`، `processpoolmap`، `propcheck`، `pubsubbroker`، `quotientfilter`، `radixtree`، `rbac`، `regalloc`، `releasechecklist`، `retrybackoff`، `robinhoodhash`، `ropestring`، `rwlockfair`، `sandbox`، `satsolve`، `segtree`، `skiplist`، `smt`، `snaptest`، `ssabuild`، `suffixarray`، `symexec`، `tailcall`، `thompsonregex`، `threadpoolmap`، `tokenbucket`، `versionbump`، `vmap`، `vss`، `wheelbuild`، `workstealing`، `zkor`


## نمایهٔ توابع کمپین نهم (۹۷۱ تا ۱۰۰۰)

`alphagate`، `bigmatstress`، `codesecurityscan`، `compatcorpus`، `contribguidegen`، `ctrlscriptsuite`، `dependencyaudit`، `doctorcheck`، `entrypointgen`، `errhelpaudit`، `finalsmokesuite`، `iescriptsuite`، `knownlimitsgen`، `licenseaudit`، `memregress`، `oneclickinstall`، `orscriptsuite`، `perfregress`، `portablezip`، `pypimetacheck`، `releasecertificate`، `releasemanifest`، `releasenotesgen`، `roadmapgen`، `sdistbuild`، `selftestcmd`، `startuptime`، `statscriptsuite`، `uninstallplan`، `updatecheck`
