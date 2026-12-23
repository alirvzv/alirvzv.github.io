# تراز — صف توسعهٔ خودکار (حلقهٔ خودبهبوددهنده)

آغاز: ۲۰۲۶-۱۲-۲۱ ۱۹:۰۸ تهران، به دستور وفا. هر اجرا یک مورد از صف را
بردارد، بسازد، تست کند، نتیجه را در LEARNING-fa.md ثبت کند و مورد را تیک بزند.
قانون‌ها: تست‌ها همیشه سبز بمانند؛ قابلیت بی‌تست تحویل نشود؛ اگر موردی گیر کرد،
دلیلش را بنویس و برو مورد بعد؛ هیچ انتشار بیرونی؛ نام فایل‌ها فعلاً عوض نشود.

## صف
- [x] اندیس‌گذاری کامل: A(2,:) و A(:,1) و A(end) و برش بازه‌ای A(1:2,:) — تمام ۲۰۲۶-۱۲-۲۱ (۵۲ تست سبز؛ مقداردهی اندیسی و رشد با صفر هم آمد)
- [x] تابع بی‌نام @(x) x^2 و nargin/nargout پایه — تمام ۲۰۲۶-۱۲-۲۱ (۶۷ تست سبز؛ دستگیرهٔ @نام، capture با مقدار، ورودی پیش‌فرض با nargin و خروجی شرطی با nargout هم آمد)
- [x] رشته و الحاق رشته با + و sprintf پایه — تمام ۲۰۲۶-۱۲-۲۱ (۸۷ تست سبز؛ fprintf و num2str/strcat/strcmp و سرکوب خروجی با ; هم آمد)
- [x] جعبه‌ابزار صنایع ۲: CPM/PERT (مسیر بحرانی) — تمام ۲۰۲۶-۱۲-۲۱ (۱۰۶ تست سبز؛ جدول ES/EF/LS/LF/شناوری/بحرانی، مدت پروژه و مسیر بحرانی، sigma در PERT؛ نشت nargout بیرونی به درون تابع هم در راه درست شد)
- [x] جعبه‌ابزار صنایع ۳: مدل‌های موجودی (ROP، نقطهٔ سفارش با تقاضای متغیر، EPQ) — تمام ۲۰۲۶-۱۲-۲۱ (۱۲۶ تست سبز؛ rop قطعی و متغیر با موجودی اطمینان، epq با Q/Imax/هزینهٔ سالانه)
- [x] جعبه‌ابزار صنایع ۴: پیش‌بینی تقاضا (میانگین متحرک، هموارسازی نمایی) — تمام ۲۰۲۶-۱۲-۲۱ (۱۵۰ تست سبز؛ movavg و expsmooth با بردار پیش‌بینی و MAE/RMSE، f(end) پیش‌بینی دورهٔ بعد)
- [x] جعبه‌ابزار صنایع ۵: کنترل کیفیت (حدود کنترل X-bar/R ساده) — تمام ۲۰۲۶-۱۲-۲۱ (۱۶۶ تست سبز؛ xbarr با جدول میانگین/دامنه/پرچم خروج از کنترل، حدود [LCL CL UCL] برای هر دو نمودار و برآورد sigma، زیرگروه ۲ تا ۱۰)
- [x] رسم نمودار متنی/ASCII برای plot پایه — تمام ۲۰۲۶-۱۲-۲۱ (۱۸۹ تست سبز؛ plot(y)/plot(x,y)/ستون‌های ماتریس/جفت‌های چندگانه، سبک خط و نشانگر، title/xlabel/ylabel، hold/grid/clf، NaN به‌صورت گسست؛ شمارهٔ خط خطای عبارت و فراخوانی تابع بی‌خروجی هم در راه درست شد)
- [x] خواندن CSV با readmatrix پایه — تمام ۲۰۲۶-۱۲-۲۱ (۲۱۶ تست سبز؛ تشخیص خودکار جداکننده و سربرگ، ممیز اعشاری در فایل‌های نقطه‌ویرگولی، خانهٔ خالی/متنی NaN، گزینه‌های Delimiter/NumHeaderLines/DecimalSeparator/Range؛ چاپ NaN/Inf در disp هم در راه درست شد)
- [x] محیط تعاملی REPL ساده با تاریخچه — تمام ۲۰۲۶-۱۲-۲۱ (۲۴۸ تست سبز؛ ماندگاری متغیر/تابع و ans، پژواک متلبی و سرکوب با ;، بلوک چندخطی و ادامهٔ خط، تاریخچهٔ فایلی با فراخوانی و تکمیل Tab، who/whos/clear/clc/history، نمودار معوق با drawnow)
- [x] بهینه‌سازی سرعت حلقه و محک ساده (عدد واقعی، نه حدس) — تمام ۲۰۲۶-۱۲-۲۱ (۲۷۲ تست سبز؛ bench.py با نتیجهٔ سنجیده‌شده و tic/toc، حلقهٔ اسکالر ۱٫۹ برابر و مقداردهی اندیسی ۳٫۴ برابر در سنجش هم‌شرایط پیش/پس؛ معنای مقداری متلب در نوشتن درجا با تست نگه داشته شد)
- [x] مستندات توابع: help هر builtin — تمام ۲۰۲۶-۱۲-۲۱ (۲۸۶ تست سبز؛ هر ۵۴ builtin با امضا و شرح فارسی و مثال اجراشدنی، فهرست گروه‌بندی‌شده با help خالی، صورت فرمان help sqrt، برگرداندن متن با s = help('sqrt') و پیشنهاد نزدیک‌ترین نام در خطا؛ صف تمام شد)

## معیار توقف حلقه
ساعت ۰۱:۰۰ بامداد ۲۰۲۶-۱۲-۲۲ تهران یا تمام‌شدن صف؛ هر کدام زودتر رسید،
حلقه خودش را خاموش کند و گزارش جمع‌بندی بدهد.

## فاز دوم — به سوی جامعیت (دستور وفا ۲۰۲۶-۱۲-۲۱ ۲۱:۰۹)
هدف: دست‌کم ۱۰۰۰ فاز توسعهٔ پنج‌دقیقه‌ای تا تراز به سطحی برسد که ادعای
«کامل و جامع» برای مهندسی صنایع و محاسبات عددی پایه موجه باشد.
هر اجرا = یک فاز. شمار فازها در PHASES-fa.md ثبت می‌شود.
صف زیر بذر است؛ وقتی کمتر از ۲۰ مورد ماند، حلقه خودش صف را با
موارد تازه از نقشهٔ جامعیت (زبان، عددی، آمار، صنایع، ابزار، مستندات،
تست/فاز، سرعت، سازگاری متلب) گسترش می‌دهد و ادامه می‌دهد.
توقف فقط با دستور وفا یا رسیدن به ۱۰۰۰ فاز و گزارش نهایی.

### زبان و هسته
- [x] عملگرهای منطقی برداری و ماسک بولی کامل — تمام ۲۰۲۶-۱۲-۲۱، فاز ۱۳ (۳۰۳ تست سبز؛ نوع منطقی واقعی، & و | و ~ عنصربه‌عنصر با اولویت متلب، ماسک A(A>2) و A(mask,:) و مقداردهی با ماسک، logical/islogical/any/all/and/or/xor/not/nnz/true/false؛ شرط برداری if به معنای متلب برگشت)
- [x] سلول‌آرایه cell و {} و cellfun — تمام ۲۰۲۶-۱۲-۲۱، فاز ۱۴ (۳۲۵ تست سبز؛ literal و محتوا/زیرسلول، رشد با [] و حذف، فهرست چندمقداری C{:} در انتساب/ورودی/literal، الحاق، cellfun با UniformOutput و cell2mat/num2cell/iscell؛ معنای مقداری در کپی و آرگومان تابع نگه داشته شد)
- [x] struct و فیلد و structfun — تمام ۲۰۲۶-۱۲-۲۱، فاز ۱۵ (۳۵۵ تست سبز؛ s.x و ساخت خودکار، آرایهٔ ساختار و رشد با فیلد خالی، فهرست چندمقداری S.x و [S.x]=deal، فیلد تو‌در‌تو/پویا و هدف‌های فیلدی در [a,b]=...، الحاق و حذف و ترانهاده، struct/isstruct/fieldnames/isfield/rmfield/orderfields/structfun/getfield/setfield/deal با راهنما؛ معنای مقداری در کپی و آرگومان تابع نگه داشته شد)
- [x] چندبعدی ND و reshape/permute/squeeze — تمام ۲۰۲۶-۱۲-۲۱، فاز ۱۶ (۳۸۲ تست سبز؛ zeros/ones/true چندبعدی و بردار اندازه، اندیس A(i,j,k)/صفحه/end/خطی و فروپاشی بعدهای پایانی، مقداردهی رشدکننده و حذف صفحه‌ای، reshape ستون‌به‌ستون با [] نامعلوم، permute/ipermute/squeeze/cat/horzcat/vertcat/repmat/ndims/numel و گزاره‌های شکل، size چندخروجی و dim فراتر از بعدها، پخش ضمنی چپ‌محور و ترانهادهٔ ND؛ سلول/ساختار در reshape و مانند آن دوبعدی ماند)
- [x] switch/case و try/catch و error/warning — تمام ۲۰۲۶-۱۲-۲۱، فاز ۱۷ (۴۱۵ تست سبز؛ case سلولی و otherwise و ارزیابی تنبل، catch با ME شامل message/identifier/stack، error با شناسه و قالب sprintf و MException/rethrow/assert، warning با off/on/query و بازگردانی وضعیت و lastwarn/lasterror)
- [x] توابع تو‌در‌تو و closure کامل — تمام ۲۰۲۶-۱۲-۲۱، فاز ۱۸ (۴۴۰ تست سبز؛ محیط مشترک ایستا به قاعدهٔ متلب، خواهرها و ارجاع پیشرو، دستگیرهٔ @تو‌در‌تو به‌مثابهٔ closure پس از بازگشت والد و مستقل در هر فراخوانی، نوه و عمو، سایه بر تابع هم‌نام بیرونی و نامرئی بیرون والد؛ گرفتن مقداری تابع بی‌نام سر جایش ماند)
- [x] varargout و varargin — تمام ۲۰۲۶-۱۲-۲۱، فاز ۱۹ (۴۷۶ تست سبز؛ varargin سلول 1xN و خالی 1x0، varargout از سلول خالی با رشد {end+1} و خطای خانهٔ خواسته‌شدهٔ بی‌مقدار، nargin/nargout اعلام‌شده منفی، تابع بی‌نام @(x,varargin)، خواندن varargin والد و پرکردن varargout والد از تو‌در‌تو، جای نادرست خطای نحوی، length هر مقدار خالی صفر شد)
- [x] کلاس ساده classdef پایه — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۰ (۵۱۵ تست سبز؛ کلاس مقداری و handle، ویژگی با دسترسی و اعتبارسنجی اندازه/نوع و Constant/Dependent با get/set، سازنده و متد نمونه/ایستا/خصوصی و سربار عملگر و eq پیش‌فرض، ارث‌بری تکی با obj@Super و method@Super، آرایهٔ شیء و isa/class/properties/methods و help کلاس؛ ویرگول جداکنندهٔ دستور هم در راه آمد)
- [x] عملگرهای مجموعه union/intersect/setdiff/unique — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۱ (۵۵۵ تست سبز؛ setxor هم آمد، ia/ib/ic با نخستین رخداد و 'last' برای unique، 'stable' و 'rows'، NaNهای متمایز، سلول رشته‌ها و رشتهٔ حرف‌به‌حرف و منطقی، جهت سطر/ستون و شکل خالی به قاعدهٔ متلب)
- [x] مرتب‌سازی sort/sortrows و جست‌وجو find/ismember — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۲ (۵۹۷ تست سبز؛ sort روی نخستین بعد ناتکی/dim با descend و MissingPlacement و اندیس پایدار، sortrows لغت‌نامه‌ای با ستون منفی و جهت سلولی، find خطی ستون‌به‌ستون با n/last و [row,col,v]، ismember با Locb کمترین اندیس و rows؛ NaN در sort صعودی آخر و نزولی اول، در find ناصفر و در ismember هرگز عضو نیست)
### عددی
- [x] جبر خطی: eig/svd/qr/lu/chol و حل دستگاه — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۳ (۶۳۹ تست سبز؛ حل با A\b در هر سه رژیم مربعی/فرامعین/فرومعین و هشدار تکین، eig مختلط با real/imag/conj و ترانهادهٔ مزدوج، qr با محورگیری و lu با P و chol با [R,p]، همراهان norm/rank/pinv/cond/diag/trace و ثابت‌های inf/nan؛ شمار builtinها ۱۳۳)
- [x] درون‌یابی interp1 و برازش polyfit — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۴ (۶۶۴ تست سبز؛ interp1 با linear/nearest/next/previous/pchip/cubic/spline/makima و برون‌یابی extrap/مقدار جایگزین و v ماتریسی و x نزولی و صورت interp1(v,xq)، polyfit با S و mu و وزن و هشدار درجهٔ بیش از داده، polyval با delta و polyder/polyint؛ شمار builtinها ۱۳۸)
- [x] انتگرال و مشتق عددی trapz/quad/diff/gradient — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۵ (۶۸۹ تست سبز؛ cumtrapz و integral هم آمدند، integral با حد نامتناهی و AbsTol/RelTol/Waypoints/ArrayValued، quad سیمپسون تطبیقی، gradient ماتریسی [FX,FY] با گام/مختصات؛ شمار builtinها ۱۴۴)
- [x] حل معادله fzero و دستگاه غیرخطی fsolve پایه — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۶ (۷۱۰ تست سبز؛ fzero برنت با حدس اسکالر گسترش‌یابنده و بازهٔ [a b]، fsolve لونبرگ–مارکوارت با ژاکوبین تفاضل پیشرو و دستگاه فرامعین، optimset با TolX/TolFun/Display/MaxIter و exitflag/output/ژاکوبین؛ شمار builtinها ۱۴۷)
- [x] ODE ساده ode45 پایه — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۷ (۷۳۶ تست سبز؛ ode45 دورماند–پرینس و ode23 بوگاکی–شامپین تطبیقی با FSAL، tspan دوتایی/نقطه‌ای و وارونه، sol و deval هرمیتی، odeset با RelTol/AbsTol/MaxStep/InitialStep/Refine/Stats/NormControl، Events پایانی/ناپایانی با جهت و OutputFcn/OutputSel؛ شمار builtinها ۱۵۱)
- [x] بهینه‌سازی fminsearch و fmincon پایه — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۸ (۷۶۴ تست سبز؛ fminsearch سیمپلکس Nelder-Mead با x0 ماتریسی و شکل ماندگار، fminbnd مقطع طلایی هم آمد، fmincon با SQP و قید خطی/برابری/کران/nonlcon و lambda ضریب‌های KKT و grad و hessian و exitflag ‏-2 برای ناشدنی؛ شمار builtinها ۱۵۴)
- [x] FFT و پردازش سیگنال پایه — تمام ۲۰۲۶-۱۲-۲۱، فاز ۲۹ (۸۰۳ تست سبز؛ fft/ifft با n و dim و 'symmetric' و fft2/ifft2 و fftn/ifftn و fftshift/ifftshift و conv با full/same/valid و filter با zi/zf و dim و nextpow2 و همراه sin/cos/exp عنصر‌به‌عنصر؛ برش بخش موهومی در اندیس اسکالر مختلط هم در راه درست شد؛ شمار builtinها ۱۶۸)
- [x] اعداد مختلط کامل — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۰ (۸۲۶ تست سبز؛ لفظ 3+4i/2.5j و ثابت i/j سایه‌پذیر، complex/angle/unwrap/cplxpair و خانوادهٔ مثلثاتی/لگاریتمی tan/asin/acos/atan/atan2/sinh/cosh/tanh/log/log2/log10/hypot/sign، sqrt و توان منفی مختلط شدند؛ شمار builtinها ۱۸۵)
### آمار و احتمال
- [x] توزیع‌ها: نرمال، پواسون، نمایی، یکنواخت (pdf/cdf/inv/rnd) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۱ (۸۴۹ تست سبز؛ rng با بذر و ساختار بازگشتی و rand/randn/randi/randperm هم آمدند تا rnd تکرارپذیر شود؛ شمار builtinها ۲۰۶)
- [x] آزمون فرض t-test و chi-square — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۲ (۸۷۱ تست سبز؛ tpdf/tcdf/tinv و chi2pdf/chi2cdf/chi2inv و ttest تک‌نمونه‌ای/جفتی/ستونی و ttest2 ادغام‌شده/ولچ و chi2gof و crosstab با Alpha/Tail؛ شمار builtinها ۲۱۶)
- [x] رگرسیون خطی و ANOVA پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۳ (۸۸۹ تست سبز؛ regress با bint/rint/stats و fitlm/predict و anova1/anova2 با جدول سلولی و اثر متقابل، توزیع F هم آمد؛ شمار builtinها ۲۲۴)
- [x] شبیه‌سازی مونت‌کارلو و rng با seed — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۴ (۹۰۲ تست سبز؛ montecarlo با se و بازهٔ اطمینان و برآورد pi، bootstrp و lhsdesign، همه از جریان rng و تکرارپذیر با بذر؛ شمار builtinها ۲۲۷)
### مهندسی صنایع
- [x] صف M/M/c و M/G/1 و شبکهٔ صف — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۵ (۹۱۸ تست سبز؛ mmc با P0/Pw و mg1 پولاچک–خینچین و mmck ظرفیت محدود و erlangb/erlangc و شبکهٔ جکسون باز با معادلات ترافیک؛ شمار builtinها ۲۳۳)
- [x] موجودی: EOQ با کمبود، چندکالایی، newsvendor — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۶ (۹۲۸ تست سبز؛ eoqshort پس‌افت با Imax/Smax/TC، eoqjoint چرخهٔ مشترک چندکالایی، newsvendor نرمال با نسبت بحرانی و امید کمبود/مازاد/هزینه؛ شمار builtinها ۲۳۶)
- [x] برنامه‌ریزی تولید: MRP و بالانس خط — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۷ (۹۳۹ تست سبز؛ mrp چندسطحی با کد سطح پایین و دستهٔ ثابت و موجودی پیش‌بینی‌شده، linebal با وزن موقعیتی RPW و کارایی/بیکاری، takt هم آمد؛ شمار builtinها ۲۳۹)
- [x] زمان‌بندی: Johnson و SPT/EDD و گانت متنی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۸ (۹۴۹ تست سبز؛ johnson دوماشینه با جدول و بیکاری ماشین ۲، jobsched با spt/edd/fcfs/lpt/slack و معیار دیرکرد، gantt متنی پیاپی و start/finish با مقیاس ۶۰ نویسه؛ شمار builtinها ۲۴۲)
- [x] حمل‌ونقل و تخصیص (transportation/assignment) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۳۹ (۹۵۷ تست سبز؛ transport با X/total/slack و نامتوازن آشکار، assignment مجارستانی با pairs/total/assign و مستطیلی و 'max'؛ شمار builtinها ۲۴۴)
- [x] برنامه‌ریزی عدد صحیح intprog پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۰ (۹۶۵ تست سبز؛ intprog/intlinprog آمیخته با intcon و 'all' و Aeq/lb/ub و []، exitflag ‏1/-2/-3 و output ساختاری؛ شمار builtinها ۲۴۶)
- [x] تصمیم‌گیری: درخت تصمیم و AHP — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۱ (۹۷۳ تست سبز؛ dectree برگشت با kind/parent/prob/payoff و choice/tbl، emv با EVPI/EOL، ahp با وزن بردار ویژه و CI/CR ساعتی؛ شمار builtinها ۲۴۹)
- [x] قابلیت اطمینان: Weibull و MTBF — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۲ (۹۸۳ تست سبز؛ wblfit برازش MLE با سانسور راست و wblrel با R/hazard/pdf و mtbf و avail و sysrel سری/موازی/k از n؛ شمار builtinها ۲۵۴)
- [x] کنترل کیفیت: p-chart و c-chart و Cp/Cpk — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۳ (۹۹۲ تست سبز؛ pchart با n متغیر و npchart و cchart و uchart و capability با Cp/Cpk/Pp/Ppk و sigma درون‌گروهی Rbar/d2 و مشخصهٔ یک‌طرفه؛ شمار builtinها ۲۵۹)
- [x] پیش‌بینی: Holt-Winters و رگرسیون زمانی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۴ (۱۰۰۰ تست سبز؛ holt با روند و holtwinters جمعی با مقداردهی آغازین دقیق برای روند+فصل و trendfc چندجمله‌ای با R2 و seasidx ضربی؛ شمار builtinها ۲۶۳)
### ابزار و تجربه
- [x] خروجی SVG برای plot — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۵ (۱۰۱۰ تست سبز؛ saveas/exportgraphics/print با '-dsvg'، اندازهٔ دلخواه و Width/Height، عنوان/برچسب/شبکه/سبک خط و نشانگر و گسست NaN؛ شمار builtinها ۲۶۶)
- [x] خواندن/نوشتن Excel و JSON — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۶ (۱۰۲۲ تست سبز؛ writematrix/writecell/readcell برای csv و xlsx با Sheet/Delimiter و readmatrix برای xlsx/JSON، jsonencode/jsondecode با شکل متلبی؛ xlsx فقط با کتابخانهٔ استاندارد و سازگاری دوجهته با openpyxl سنجیده شد؛ شمار builtinها ۲۷۱)
- [x] اسکریپت‌نویسی فایل و مسیر و زمان — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۷ (۱۰۳۳ تست سبز؛ fopen/fclose/fgetl/fgets/feof/frewind/ftell/fseek/fread/fwrite و fprintf با fid، dir/ls/pwd/cd/mkdir/rmdir/delete/exist/fileparts/fullfile/filesep/pathsep/tempdir/tempname/getenv، now/date/clock/datestr/datenum/datevec/pause و run/eval در فضای کاری جاری؛ شمار builtinها ۳۰۵)
- [x] پروفایل سرعت و گزارش پوشش تست — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۸ (۱۰۴۳ تست سبز؛ profile on/off/clear/info/viewer/status با FunctionTable و زمان کل/خود و timeit، صورت فرمان profile on و hold/grid هم آمد، coverage_report.py با sys.monitoring و گزارش COVERAGE-fa.md: پوشش mr.py ‏۸۵٫۵٪ از ۱۲۶۹۸ خط اجرایی؛ شمار builtinها ۳۰۷)
- [x] بسته‌بندی نصب و دستور taraz در خط فرمان — تمام ۲۰۲۶-۱۲-۲۲، فاز ۴۹ (۱۰۴۷ تست سبز؛ pyproject.toml با اسکریپت taraz و install.sh بی‌شبکه و ./taraz، خط فرمان --help/--version/-e/-batch با کد خروج ۰/۱/۲ و version در زبان؛ نصب واقعی با pip در مقصد موقت سنجیده شد؛ شمار builtinها ۳۰۸)
- [x] مستندات فارسی کامل و مثال‌های درسی صنایع — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۰ (۱۰۴۹ تست سبز؛ DOCS-fa.md با ۱۶ فصل و ۱۶ بلوک مثال اجراشدنی که تست همه را اجرا می‌کند و نمایهٔ هر ۳۰۸ builtin؛ README به آن پیوند دارد)

### گسترش صف — ۲۰۲۶-۱۲-۲۲ (فاز ۳۲، کمتر از ۳۰ مورد مانده بود)
- [x] آمار توصیفی: std/var/median/mode/prctile/quantile/iqr/skewness/kurtosis — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۱ (۱۰۶۰ تست سبز؛ dim و vecdim و 'all' و 'omitnan'، w نمونه/جمعیت، [v,m]=var و [m,f]=mode، صدک با درون‌یابی خطی و p برداری، flag تصحیح اریبی چولگی/کشیدگی؛ شمار builtinها ۳۱۷)
- [x] همبستگی و کوواریانس corrcoef/cov و آزمون همبستگی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۲ (۱۰۶۷ تست سبز؛ cov ماتریسی/جفتی/وزن‌دار با 'omitrows'، corrcoef با [R,P,RL,RU] فیشر و Rows سه‌گانه، corr پیرسون/اسپیرمن/کندال با p و Tail؛ شمار builtinها ۳۲۰)
- [x] توزیع‌های بیشتر: binomial و geometric و hypergeometric (pdf/cdf/inv/rnd) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۳ (۱۰۷۷ تست سبز؛ binopdf/binocdf/binoinv/binornd و geopdf/geocdf/geoinv/geornd با پشتیبانی شکست‌پیش‌ازموفقیت و hygepdf/hygecdf/hygeinv/hygernd با cdf بازگشتی، همه از جریان rng و تکرارپذیر با بذر؛ شمار builtinها ۳۳۲)
- [x] توزیع‌های بیشتر ۲: beta و gamma و lognormal و Weibull (pdf/cdf/inv/rnd) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۴ (۱۰۸۸ تست سبز؛ betapdf/gampdf/lognpdf/wblpdf با cdf/inv/rnd، چگالی نقطهٔ پایانی بر حسب شکل، logn با پیش‌فرض mu=0 و sigma=1؛ شمار builtinها ۳۴۸)
- [x] آزمون ناپارامتری: signrank و ranksum و kruskalwallis پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۵ (۱۰۹۷ تست سبز؛ [p,h,stats] با Method دقیق/تقریبی و Tail/Alpha، شمارش دقیق روی رتبه‌های مشاهده‌شده با تساوی، kruskalwallis با جدول رتبه‌ای و تصحیح تساوی؛ شمار builtinها ۳۵۱)
- [x] برازش توزیع fitdist پایه و نمودار qqplot متنی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۶ (۱۱۰۶ تست سبز؛ fitdist برای هشت توزیع با MLE و ساختار ParameterValues/Params/NLogL/Mean/Variance، qqplot نرمال/دونمونه‌ای/برابر pd با خط مرجع چارکی و خروجی [q,y]؛ شمار builtinها ۳۵۳)
- [x] زبان: رشتهٔ string با کوتیشن دوتایی و string array پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۷ (۱۱۲۱ تست سبز؛ "abc" اسکالر 1x1 در برابر char ‏1x3، آرایهٔ رشته و <missing> با strings/missing/ismissing، الحاق + و مقایسهٔ عنصری، string/char/cellstr/strlength/contains/startsWith/endsWith/count/erase/replace/split/join/strip، اندیس و رشد و حذف و sort/unique و for/switch رشته‌ای؛ شمار builtinها ۳۷۰)
- [x] زبان: table پایه با ستون نام‌دار و خواندن readtable — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۸ (۱۱۳۶ تست سبز؛ table با نام از متغیر ورودی و VariableNames/RowNames، دسترسی T.Var و T{:,var} و T(rows,vars) با ماسک و نام سطر، مقداردهی و متغیر تازه و سطر تازه و حذف، sortrows با نام و جهت، head/tail/summary، addvars/removevars/renamevars، table2array/array2table/struct2table/table2struct، الحاق افقی/عمودی، readtable/writetable برای CSV و Excel و JSON با استنتاج نوع ستون؛ شمار builtinها ۳۸۶)
- [x] زبان: datetime و duration پایه و datevec/datenum — تمام ۲۰۲۶-۱۲-۲۲، فاز ۵۹ (۱۱۵۰ تست سبز؛ datetime از مؤلفه/متن/datevec/datenum و 'now'/'today' و Format، فیلدهای Year تا Second و year/month/day/hour/minute/second/weekday، duration و years/days/hours/minutes/seconds/milliseconds، حساب datetime±duration و تفاضل و NaT، آرایه و sort/min/max/diff/unique و mean، datenum/datevec/datestr روی datetime و ستون datetime در جدول؛ شمار builtinها ۴۰۴)
- [x] زبان: containers.Map پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۰ (۱۱۶۴ تست سبز؛ کلید char/double مرتب، handle و اشتراک alias، keys/values/isKey/remove و Count/KeyType/ValueType و UniformValues؛ شمار builtinها ۴۰۸)
- [x] زبان: global و persistent در تابع — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۱ (۱۱۷۶ تست سبز؛ انبار سراسری مشترک اسکریپت/تابع/تو‌در‌تو/متد، persistent هر تابع و هر نمونهٔ تو‌در‌تو با آغاز []، clear f و clear all/global در REPL)
- [x] زبان: arguments block اعتبارسنجی ورودی تابع — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۲ (۱۱۹۰ تست سبز؛ اندازه/کلاس/تبدیل char↔string و logical↔double، پیش‌فرض موقعیتی، گزینهٔ نام‌دار opts.field با جفت نام/مقدار یا struct، اعتبارسنج‌های mustBe* و (Output) و (Repeating)، در متد و تو‌در‌تو هم)
- [x] زبان: import و بستهٔ +pkg پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۳ (۱۲۱۰ تست سبز؛ پوشهٔ +pkg و +pkg/+sub تو‌در‌تو روی مسیر جست‌وجو با addpath/rmpath/path/which، فراخوانی pkg.f و کلاس بسته با ثابت و متد ایستا، import pkg.f و import pkg.* و چندوارداتی با تقدم صریح بر ستاره‌ای و محلی‌ماندن import درون تابع، @pkg.f، تابع private فقط درون بسته، زیرتابع محلی فایل، فایل تابع/اسکریپت روی مسیر با نام خودش و بارگذاری دوبارهٔ فایل ویرایش‌شده؛ شمار builtinها ۴۱۲)
- [x] عددی: expm/logm/sqrtm ماتریسی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۴ (۱۲۲۱ تست سبز؛ funm با دستگیره/نام/تابع کاربر هم آمد و exp/log/sqrt در آن به الگوریتم دقیق می‌رود، logm با exitflag برای مقدار ویژهٔ نامثبت، sqrtm اصلی مختلط برای مقدار ویژهٔ منفی؛ شمار builtinها ۴۱۶)
- [x] عددی: linsolve و lsqminnorm و mldivide کامل ND — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۵ (۱۲۳۲ تست سبز؛ linsolve با opts ساختاری LT/UT/POSDEF/SYM/UHESS/RECT/TRANSA و R معکوس عدد وضعیت، lsqminnorm کمترین نرم با tol، تقسیم چپ و راست صفحه‌ای ND با پخش بعد صفحه و pagemldivide/pagemrdivide/mldivide/mrdivide؛ شمار builtinها ۴۲۲)
- [x] عددی: roots و residue و conv/deconv چندجمله‌ای کامل — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۶ (۱۲۴۲ تست سبز؛ roots ستونی با جفت مختلط و ثابت []، poly از ریشه و مشخصهٔ ماتریس، deconv وارونهٔ conv با باقیماندهٔ هم‌اندازهٔ صورت، residue کسر جزئی با قطب تکراری و صورت وارونه؛ شمار builtinها ۴۲۶)
- [x] عددی: spline و ppval و csape پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۷ (۱۲۵۳ تست سبز؛ فرم pp متلبی با breaks/coefs/pieces/order/dim، spline not-a-knot و clamped با شیب سر و مقدار برداری، csape با complete/second/variational/periodic، pchip شکل‌نگه‌دار و ppval/fnval/fnder/mkpp/unmkpp؛ شمار builtinها ۴۳۴)
- [x] عددی: ode15s سخت و bvp4c پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۸ (۱۲۶۳ تست سبز؛ ode15s BDF مرتبهٔ متغیر با رابط ode45 و Jacobian/Mass در odeset و Events و sol/deval، bvp4c هم‌مکانی با bvpinit حدس ثابت/تابعی/جواب پیشین و bvpset با RelTol/AbsTol/NMax/SingularTerm؛ شمار builtinها ۴۳۸)
- [x] عددی: quad2d و integral2 و dblquad — تمام ۲۰۲۶-۱۲-۲۲، فاز ۶۹ (۱۲۷۳ تست سبز؛ integral2 با ناحیهٔ ymin(x) تا ymax(x) و حدود نامتناهی و Method خودکار/کاشی‌بندی/تودرتو، quad2d کاشی‌بندی تطبیقی با MaxFunEvals، dblquad قدیمی با tol، انتگرال مختلط و اصلاح disp مختلط اسکالر در راه؛ شمار builtinها ۴۴۱)
- [x] عددی: lsqnonlin و lsqcurvefit پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۰ (۱۲۸۲ تست سبز؛ trust-region-reflective با ژاکوبین تفاضل متناهی، کران و lambda.lower/upper و resnorm/residual/jacobian و exitflag متلبی، برازش نمایی پارامترها را دقیق برگرداند؛ شمار builtinها ۴۴۳)
- [x] عددی: ga و simulannealbnd پایه (بهینه‌سازی سراسری) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۱ (۱۲۹۳ تست سبز؛ ga با انتخاب تورنمنتی و آمیزش و جهش گاوسی کاهنده و جریمهٔ قید خطی/غیرخطی و IntCon و HybridFcn fminsearch، simulannealbnd با سرمایش هندسی و بازگرمایش، هر دو روی جریان rng و تکرارپذیر با بذر، gaoptimset/saoptimset هم آمدند؛ شمار builtinها ۴۴۷)
- [x] عددی: linprog سیمپلکس کامل با کران و برابری — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۲ (۱۳۰۵ تست سبز؛ [x,fval,exitflag,output,lambda] با Aeq/beq و lb/ub اسکالر و برداری و متغیر آزاد با lb=-inf، exitflag ‏-2/-3 با x خالی، lambda با علامت متلب، صورت problem struct و optimset('linprog')؛ lb پیش‌فرض 0 ماند تا سازگاری عقب‌رو نشکند)
- [x] صنایع: شبیه‌سازی رویداد گسسته صف با تقویم رویداد — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۳ (۱۳۱۵ تست سبز؛ desqueue با تقویم رویداد heap و خروج پیش از ورود در یک لحظه، ردّ ثبت‌شده و صورت mm1/mmc از جریان rng، ظرفیت و مشتری ازدست‌رفته، میانگین زمانی دقیق و دفتر رویداد log؛ شمار builtinها ۴۴۸)
- [x] صنایع: برنامه‌ریزی پویا و مسیر کوتاه‌ترین Dijkstra/Floyd — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۴ (۱۳۲۶ تست سبز؛ dijkstra با dist/path/pred و floyd با D/nxt و وزن منفی و خطای چرخهٔ منفی، dynprog شبکهٔ مرحله‌ای با بازگشت پسرو و knapsack ‏0/1؛ شمار builtinها ۴۵۲)
- [x] صنایع: جریان بیشینه و برش کمینه maxflow — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۵ (۱۳۳۷ تست سبز؛ maxflow ادموندز–کارپ با F شدنی و پایستگی و برش cs/ct که ظرفیتش برابر flow است، یال پادموازی خالص‌سازی شد؛ شمار builtinها ۴۵۳)
- [x] صنایع: درخت پوشای کمینه و TSP ابتکاری — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۶ (۱۳۵۰ تست سبز؛ mst کراسکال با جنگل کمینه و ncomp، tsp نزدیک‌ترین همسایه از هر شروع + relocate/swap/2-opt و صورت coords، بهینهٔ مثال نامتقارن با شمارش کامل سنجیده شد؛ شمار builtinها ۴۵۵)
- [x] صنایع: زمان‌بندی پروژه با منابع محدود RCPSP ابتکاری — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۷ (۱۳۶۲ تست سبز؛ rcpsp تولید سریالی با پنج قاعدهٔ اولویت lft/mtslk/grpw/lpt/spt و 'best'، tbl و profile منابع و info با کران پایین، چندمنبعی و فعالیت مجازی؛ شمار builtinها ۴۵۶)
- [x] صنایع: مکان‌یابی تسهیلات و p-median ابتکاری — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۸ (۱۳۷۶ تست سبز؛ pmedian با شمارش دقیق تا C(n,p)≤20000 و وگرنه greedy+swap، weber تک‌تسهیلات با Weiszfeld و آزمون زیرگرادیان نقطهٔ تقاضا؛ شمار builtinها ۴۵۸)
- [x] صنایع: مدل‌های صف اولویت و تعطیلی سرور — تمام ۲۰۲۶-۱۲-۲۲، فاز ۷۹ (۱۳۹۰ تست سبز؛ priqueue با فرمول Cobham در دو انضباط nonpreemptive و preemptive و قانون پایستگی، vacqueue تعطیلی چندباره با ماندهٔ E[V^2]/(2E[V])؛ شمار builtinها ۴۶۰)
- [x] صنایع: نگهداری و تعویض: سیاست تعویض سنی و گروهی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۰ (۱۴۰۳ تست سبز؛ agerep سنی Weibull با انتگرال گامای ناقص و T=Inf وقتی نمی‌صرفد، grouprep گروهی با معادلهٔ تجدید و جدول هر T؛ شمار builtinها ۴۶۲)
- [x] صنایع: کنترل موجودی احتمالی (s,S) و مرور دوره‌ای — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۱ (۱۴۱۵ تست سبز؛ sspolicy دقیق پواسونی با موجودی موقعیتی یکنواخت و periodicrev نرمال با بازهٔ حفاظت R+L؛ شمار builtinها ۴۶۴)
- [x] صنایع: پیش‌بینی ARIMA پایه و ACF/PACF — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۲ (۱۴۲۸ تست سبز؛ acf/pacf با نوار نوفهٔ سفید و arima با OLS برای AR خالص و CSS برای MA و AIC؛ شمار builtinها ۴۶۷)
- [x] صنایع: طراحی آزمایش DOE: فاکتوریل کامل و ANOVA چندعامله — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۳ (۱۴۳۸ تست سبز؛ fullfact/ff2n با قرارداد متلب و anovan متوازن با همهٔ اثرهای متقابل و ادغام بالاترین اثر در بی‌تکرار؛ شمار builtinها ۴۷۰)
- [x] صنایع: سطح پاسخ RSM و بهینه‌سازی ترتیبی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۴ (۱۴۵۳ تست سبز؛ ccdesign با alpha چرخش‌پذیر و face/inscribed و bbdesign، rsmfit درجهٔ دوم با نقطهٔ ایستا و ماهیت از مقدار ویژه و rsmpredict، steepest مسیر صعود/نزول تندترین شیب؛ شمار builtinها ۴۷۵)
- [x] صنایع: شش‌سیگما: نمودار پارتو و هیستوگرام متنی و قابلیت فرآیند چندمتغیره — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۵ (۱۴۶۷ تست سبز؛ pareto با درصد تجمعی و برچسب، histogram/histcounts با Sturges و BinWidth/BinEdges، mcapability با بازده مشترک نرمال چندمتغیره و dpmo/sigmalevel با شیفت 1.5؛ شمار builtinها ۴۸۱)
- [x] ابزار: subplot و figure چندگانه و legend متنی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۶ (۱۴۸۲ تست سبز؛ figure/gcf/close با شکل‌های جدا، subplot شبکه‌ای کنارهم و صورت فشرده 221 و جایگزینی خانهٔ پر، legend با نشانگر سری و sgtitle، SVG تودرتوی خانه‌ها با راهنما؛ شمار builtinها ۴۸۷)
- [x] ابزار: save/load فایل .mat پایه (قالب خود تراز) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۷ (۱۴۹۱ تست سبز؛ سربرگ TARAZ-MAT و JSON با برگشت دقیق همهٔ نوع‌ها از جمله NaN/Inf و مختلط و دستگیرهٔ بی‌نام، صورت فرمان save data.mat x -append، load ساختاری/فضای کاری/گزینشی و whos('-file')؛ فایل متلب با نام رد می‌شود؛ شمار builtinها ۴۹۰)
- [x] ابزار: diary و echo و format long/short — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۸ (۱۴۹۹ تست سبز؛ diary ورودی و خروجی پنجرهٔ فرمان را در فایل می‌نویسد، echo خط اسکریپت را پیش از اجرا چاپ می‌کند، format با short/long/shortE/longE/shortG/longG/bank/hex/rat و compact/loose؛ شمار builtinها ۴۹۳)
- [x] ابزار: debugger پایه dbstop/dbcont در REPL — تمام ۲۰۲۶-۱۲-۲۲، فاز ۸۹ (۱۵۱۱ تست سبز؛ dbstop in f at N با شرط و dbstop if error و keyboard اعلان K>> باز می‌کنند با dbcont/dbstep/dbstep out/dbquit/dbstack و بازرسی و تغییر متغیر محلی، در اسکریپت توقف ثبت و اجرا ادامه می‌یابد؛ شمار builtinها ۵۰۱)
- [x] ابزار: تست واحد داخلی matlab.unittest پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۰ (۱۵۲۹ تست سبز؛ classdef از matlab.unittest.TestCase با بلوک‌های Test/TestClassSetup/TestMethodSetup و teardownها، verify*/assert*/assume* با AbsTol/RelTol و NaN برابر و verifyError، runtests با نتیجهٔ ساختاری Name/Passed/Failed/Incomplete/Duration/Details و assertSuccess و بارگذاری کلاس تست از فایل مسیر؛ شمار builtinها ۵۰۳)
- [x] مستندات: مثال‌های درسی صنایع فصل‌به‌فصل در README — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۱ (۱۵۳۱ تست سبز؛ ۱۲ فصل از موجودی و صف تا DOE و سطح پاسخ، هر فصل یک بلوک taraz اجراشدنی با assert روی پاسخ دست‌حساب‌شده و تست همهٔ بلوک‌ها را اجرا می‌کند)
- [x] تست فازی: fuzz عبارت و ماتریس با بذر ثابت در مجموعهٔ تست — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۲ (۱۵۳۸ تست سبز؛ ۳۰۰ عبارت اسکالر تصادفی با پاسخ مستقل پایتون، ۶۰ ماتریس و ۴۰ ماتریس مربعی و ۴۰ بازه/حلقه در برابر numpy، همه با بذر ثابت؛ در راه دو شکاف تجزیه‌گر قاعدهٔ فاصلهٔ متلب بسته شد: [0 (3-10)] و [1 -2] دو عنصرند)
- [x] سرعت: برداری‌سازی sum/mean و محک تازه با عدد واقعی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۳ (۱۵۴۳ تست سبز؛ sum/mean/prod با dim و vecdim و 'all' و omitnan و cumsum/cumprod با reverse، همه یک فراخوانی numpy بی‌حلقهٔ پایتون، bench نه مورد با عدد سنجیده‌شده؛ شمار builtinها ۵۰۶)
- [x] سازگاری متلب: فهرست تفاوت‌های شناخته‌شده و تست هر یک — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۴ (۱۵۴۷ تست سبز؛ COMPAT-fa.md با ۱۸ تفاوت D01 تا D18 و پروب تست برای هر یک، و ۲۲ builtin سازگاری تازه rem/fix/eps/isequal/flip/linspace/isnan و مانند آن؛ شمار builtinها ۵۲۸)

### گسترش صف ۲ — ۲۰۲۶-۱۲-۲۲ (فاز ۶۵، کمتر از ۳۰ مورد مانده بود)
- [x] زبان: enumeration و events در classdef پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۵ (۱۵۵۰ تست سبز؛ عضو enumeration با آرگومان سازنده و همانی و switch و enumeration('Class')، events فقط کلاس handle با NotifyAccess/ListenAccess و addlistener/notify و listener با Enabled و delete؛ شمار builtinها ۵۳۱)
- [x] زبان: abstract و Sealed و متد abstract در classdef — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۶ (۱۵۵۲ تست سبز؛ classdef (Abstract) و امضای methods (Abstract) و properties (Abstract) با فهرست عضو بی‌پیاده‌سازی در خطای ساخت، زیرکلاس ناقص هم انتزاعی می‌ماند، classdef (Sealed) زیرکلاس و methods (Sealed) بازتعریف را رد می‌کند؛ ردیف D08 سازگاری بسته شد)
- [x] زبان: copy و handle کلاس با matlab.mixin.Copyable پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۷ (۱۵۵۴ تست سبز؛ ارث از matlab.mixin.Copyable کلاس handle می‌سازد، copy(obj) و obj.copy() کپی سطحی هر عنصر با اشتراک ویژگی handle، copyElement سفارشی با copyElement@matlab.mixin.Copyable(obj)، isa به Copyable و handle؛ شمار builtinها ۵۳۲)
- [x] زبان: timetable پایه با زمان سطر و retime — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۸ (۱۵۵۶ تست سبز؛ timetable با زمان سطر datetime/duration صعودی و TT.Time و Properties.RowTimes، زیرمجموعه و head و sortrows زمانی، retime با linear/previous/next/nearest/fillwithmissing و regular با TimeStep؛ شمار builtinها ۵۳۵)
- [x] زبان: categorical پایه با categories و ismember — تمام ۲۰۲۶-۱۲-۲۲، فاز ۹۹ (۱۵۵۸ تست سبز؛ ردهٔ اسمی/ترتیبی با valueset و <undefined>، categories/countcats/isundefined و addcats/removecats/renamecats/reordercats/mergecats/setcats، مقایسه و ismember/unique/sort به ترتیب رده و double کد رده و ستون جدولی؛ شمار builtinها ۵۴۸)
- [x] زبان: dictionary پایه (کلید/مقدار مدرن) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۰ (۱۵۶۰ تست سبز؛ معنای مقداری و ترتیب درج، کلید string/char/double/datetime/categorical، keys/values/entries/numEntries/isKey/remove/lookup/insert و configureDictionary/isConfigured، ذخیرهٔ .mat برای dictionary و categorical هم آمد؛ شمار builtinها ۵۵۵)
- [x] زبان: tall و datastore پایه روی جدول بزرگ — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۱ (۱۵۶۲ تست سبز؛ datastore/tabularTextDatastore/spreadsheetDatastore با ReadSize و SelectedVariableNames و خواندن تکه‌ای read/hasdata/reset و readall، tall تنبل با ستون و حساب عنصری و پالایش سطر و کاهش و sortrows تا gather و preview سطرهای نخست و height ناشناخته NaN؛ شمار builtinها ۵۶۶)
- [x] عددی: eig تعمیم‌یافته eig(A,B) و eigs بزرگ‌ترین — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۲ (۱۵۶۳ تست سبز؛ eig(A,B) با مسیر متقارن‌معین و V متعامد نسبت به B و QZ برای B تکین با مقدار ویژهٔ inf و بردار چپ W و صورت 'vector'، eigs با k و sigmaهای largestabs/smallestabs/largestreal و shift عددی و صورت تعمیم‌یافته و دستگیرهٔ afun و flag؛ شمار builtinها ۵۶۷)
- [x] عددی: svds و qr اسپرز و ماتریس sparse پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۳ (۱۵۶۵ تست سبز؛ sparse از A و سه‌تایی i/j/v با جمع تکراری و حذف صفر صریح، عملگرها و اندیس و رشد و حذف و الحاق و نمایش ناصفرها و ذخیرهٔ .mat، issparse/full/nzmax/nonzeros/speye/sprand/sprandn/spdiags، svds با largest/smallest و flag، qr اسپرس با Q/R/E اسپرس؛ بخش sparse ردیف D09 سازگاری بسته شد؛ شمار builtinها ۵۷۷)
- [x] عددی: pcg و gmres و bicgstab حل تکراری — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۴ (۱۵۶۷ تست سبز؛ هر سه با ماتریس چگال/sparse و دستگیرهٔ @(x) A*x، پیش‌شرط‌ساز M و M1*M2 و x0، خروجی [x,flag,relres,iter,resvec] و iter جفتی gmres با restart، flagهای همگرایی/maxit/پیش‌شرط‌ساز تکین/شکست؛ شمار builtinها ۵۸۰)
- [x] عددی: ode23s و ode23t و ode23tb سخت — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۵ (۱۵۶۹ تست سبز؛ ode23t ذوزنقه‌ای A-stable و ode23tb از TR-BDF2 و ode23s از SDIRK مرتبهٔ ۲ هر دو L-stable، نیوتن ساده‌شده با ژاکوبین عددی/داده‌شده و Mass و کنترل گام گام‌دوتایی با برون‌یابی ریچاردسون، رابط و sol و Events همان ode45؛ شمار builtinها ۵۸۳)
- [x] عددی: dde23 معادلهٔ تأخیری پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۶ (۱۵۷۱ تست سبز؛ تأخیر ثابت چندگانه و history دستگیره/ثابت/sol پیشین و ddeset با InitialY/Jumps/Events، روش گام‌ها با RK45 و سقف گام کوچک‌ترین تأخیر و نقطهٔ ناپیوستگی و درون‌یابی هرمیت درجهٔ پنج تاریخچه؛ شمار builtinها ۵۸۵)
- [x] عددی: pdepe پایهٔ یک‌بعدی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۷ (۱۵۷۳ تست سبز؛ m تخت/استوانه‌ای/کروی با pdefun سه‌خروجی و bcfun چهارخروجی p+q*f=0 و دیریکله با نیوتن و پیروی زمانی، حجم محدود محافظه‌کار با وزن x^m و BDF با ژاکوبین نواری، sol سه‌بعدی t در x در n؛ شمار builtinها ۵۸۶)
- [x] عددی: fft فیلتر fir1 و butter و freqz پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۸ (۱۵۷۸ تست سبز؛ fir1 روش پنجره با hamming/hann/blackman و مرتبهٔ فرد بالاگذر با هشدار، butter دیجیتال/آنالوگ با [b,a] و [z,p,k] و فضای حالت، freqz با n/w/fs/whole و رسم متنی dB بی‌خروجی؛ شمار builtinها ۵۹۲)
- [x] عددی: spectrogram و pwelch پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۰۹ (۱۵۸۳ تست سبز؛ pwelch ولچ با پنجره/هم‌پوشانی/nfft/fs و onesided/twosided/centered/power و پیش‌فرض هشت قطعه، periodogram تک‌قطعه‌ای هم آمد، spectrogram با [s,f,t,ps] و نقشهٔ گرمایی متنی بی‌خروجی؛ شمار builtinها ۵۹۵)
- [x] عددی: interp2 و griddata و scatteredInterpolant پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۰ (۱۵۸۸ تست سبز؛ interp2 با linear/nearest/cubic/spline/makima و پالایش interp2(V,k)، griddata با linear/nearest/natural سیبسون/cubic/v4، شیء صدازدنی scatteredInterpolant و griddedInterpolant با ویژگی نوشتنی و معنای مقداری و ذخیرهٔ .mat، meshgrid/ndgrid هم آمدند؛ شمار builtinها ۶۰۱)
- [x] آمار: glmfit و رگرسیون لجستیک پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۱ (۱۵۹۴ تست سبز؛ glmfit با پنج خانوادهٔ normal/binomial/poisson/gamma/inverse gaussian و شش پیوند و IRLS با گام‌نصف‌کردن، پاسخ binomial سه‌صورت 0/1 و [موفقیت کوشش] و نسبت با Weights، گزینه‌های Constant/Weights/Offset/EstDisp، stats با se/t/p/estdisp/covb/residp، و fitglm مدل ساختاری با predict احتمالی و glmval با کران اطمینان؛ شمار builtinها ۶۰۴)
- [x] آمار: kmeans و خوشه‌بندی سلسله‌مراتبی پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۲ (۱۶۰۱ تست سبز؛ kmeans لوید با پنج فاصله و Start plus/sample/cluster/ماتریس و Replicates و EmptyAction روی جریان rng، pdist/pdist2 با ده فاصله و squareform، linkage با هفت روش و شناسهٔ ۱-مبنای متلب، cluster با maxclust/cutoff، dendrogram متنی و cophenet؛ شمار builtinها ۶۱۲)
- [x] آمار: pca و تحلیل مؤلفهٔ اصلی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۳ (۱۶۰۶ تست سبز؛ pca با شش خروجی coeff/score/latent/tsquared/explained/mu و گزینه‌های NumComponents/Centered/Algorithm svd-eig و علامت ثابت، pcacov از کوواریانس و pcares بازسازی و مانده؛ شمار builtinها ۶۱۵)
- [x] آمار: classify و knn و درخت تصمیم آماری پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۴ (۱۶۱۲ تست سبز؛ classify با پنج نوع linear/diaglinear/quadratic/diagquadratic/mahalanobis و prior تجربی/یکنواخت/برداری و posterior/logp/coeff زوجی و برچسب عددی/سلولی/رشته‌ای، knnsearch با K و Distance، fitcknn با DistanceWeight و Standardize و Prior و fitctree CART با gdi/deviance/twoing و MaxNumSplits/MinLeafSize/MinParentSize، هر دو مدل ساختاری با predict برچسب و امتیاز؛ شمار builtinها ۶۱۹)
- [x] آمار: copula و mvnrnd و توزیع چندمتغیره — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۵ (۱۶۱۷ تست سبز؛ mvnrnd با Sigma تکین و mvnpdf و mvncdf با صورت مستطیلی، کوپولای Gaussian/t چندمتغیره و Clayton/Gumbel/Frank دومتغیره با copularnd وارون‌سازی شرطی و copulapdf/copulacdf و copulafit با وارون‌سازی tau کندال و درست‌نمایی پروفایل nu و copulastat کندال/اسپیرمن؛ شمار builtinها ۶۲۷)
- [x] آمار: کنترل فرآیند چندمتغیرهٔ Hotelling T2 — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۶ (۱۶۲۲ تست سبز؛ hotellingt2 تک‌نمونه‌ای و دونمونه‌ای ادغام‌شده با [h,p,T2,stats]، t2chart فاز ۱ با حد بتا و فاز ۲ با حد F و پارامتر شناخته‌شده با حد کای‌دو، mewma با عامل کوواریانس دقیق زمان‌وابسته و حد مجانبی کای‌دو؛ شمار builtinها ۶۳۰)
- [x] صنایع: بهینه‌سازی استوار سناریویی پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۷ (۱۶۲۸ تست سبز؛ robustopt با چهار معیار minmax و expected و cvar و regret روی سناریوهای هزینه و قید مشترک و جدول هزینه و پشیمانی هر سناریو و exitflag؛ شمار builtinها ۶۳۱)
- [x] صنایع: برنامه‌ریزی خط تولید با ظرفیت و overtime — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۸ (۱۶۳۴ تست سبز؛ prodplan برنامه‌ریزی تجمیعی با ظرفیت عادی و اضافه‌کاری و پیمانکاری و پس‌افت قیمت‌دار و موجودی آغازین و ریز هزینه‌ها؛ شمار builtinها ۶۳۲)
- [x] صنایع: VRP ابتکاری با Clarke-Wright — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۱۹ (۱۶۳۹ تست سبز؛ vrp با صرفه‌جویی Clarke-Wright و صیقل 2-opt و relocate و swap و سقف شمار خودرو و صورت مختصات؛ شمار builtinها ۶۳۳)
- [x] صنایع: چیدمان تسهیلات QAP ابتکاری — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۰ (۱۶۴۳ تست سبز؛ qap با هزینهٔ مجموع F(i,j)*D(assign(i),assign(j))، شمارش دقیق همهٔ جایگشت‌ها تا ۸ تسهیلات و بالاتر ساخت حریصانه و تطبیق جریان/فاصله با نزول تعویض زوجی و شروع دوبارهٔ آشفتهٔ قطعی، info.exact مرز دقیق و ابتکاری را آشکار می‌کند؛ شمار builtinها ۶۳۴)
- [x] صنایع: زمان‌بندی flow shop چندماشینهٔ NEH — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۱ (۱۶۴۷ تست سبز؛ flowshop جایگشتی با NEH و صیقل حرکت درج و روش cds زیرمسئله‌های جانسون Campbell-Dudek-Smith، tbl زمان تکمیل هر کار روی هر ماشین و info با makespan و totalIdle؛ شمار builtinها ۶۳۵)
- [x] صنایع: تعادل مونتاژ با ایستگاه موازی و U-line — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۲ (۱۶۵۲ تست سبز؛ ulinebal با شکل u و ایستگاه تقاطعی جلو/پشت و straight، ایستگاه موازی Parallel با ظرفیت k*cycle و کارگر ceil(load/cycle) در کارایی و کار بلندتر از چرخه با نسخهٔ موازی؛ شمار builtinها ۶۳۶)
- [x] صنایع: مدل صف شبکهٔ بستهٔ Gordon-Newell — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۳ (۱۶۵۸ تست سبز؛ gordonnewell با نسبت بازدید e=e*P و تقاضای D=e./mu و کانولوشن دقیق Buzen، سرور چندگانه و گره تأخیری c=inf و bottleneck؛ شمار builtinها ۶۳۷)
- [x] صنایع: قابلیت اطمینان سیستم با مسیر و برش کمینه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۴ (۱۶۶۴ تست سبز؛ relnet با مسیرهای کمینه و برش‌های کمینه به‌صورت مجموعه ضربه‌زن، قابلیت اطمینان دقیق با فاکتورگیری و اهمیت Birnbaum و جزء مشترک چند یال و کران مسیر/برش هنگام تمام‌شدن بودجه؛ شمار builtinها ۶۳۸)
- [x] صنایع: FMEA و درخت خطا FTA پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۵ (۱۶۷۲ تست سبز؛ fmea با RPN و رتبهٔ مشترک تساوی و قاعدهٔ اقدام شدت>=9 یا RPN>=Threshold، fta با دروازهٔ AND/OR/رأی و رویداد پایهٔ تکراری هم‌id و احتمال دقیق شاخه‌زنی سه‌ارزشی و برش کمینه و اهمیت Birnbaum؛ شمار builtinها ۶۴۰)
- [x] صنایع: تحلیل پوششی داده DEA پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۶ (۱۶۷۷ تست سبز؛ dea با مدل CCR/BCC و جهت ورودی/خروجی و مرحلهٔ اسلک و پرچم کارایی ضعیف و وزن همتا و تصویر مرزی؛ شمار builtinها ۶۴۱)
- [x] صنایع: قیمت‌گذاری و درآمدزایی revenue management پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۷ (۱۶۸۳ تست سبز؛ revmgmt با Littlewood و EMSR-a و EMSR-b و سقف رزرو تودرتو، overbook با سود حاشیه‌ای دقیق دوجمله‌ای؛ شمار builtinها ۶۴۳)
- [x] ابزار: uifigure و کنترل متنی پایه در REPL — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۸ (۱۶۸۹ تست سبز؛ uifigure و هفت کنترل متنی با ویژگی اعتبارسنجی‌شده و معنای handle و رندر متنی uishow و شبیه‌سازی uiclick/uichange و callback و delete/isvalid؛ شمار builtinها ۶۵۵)
- [x] ابزار: publish و خروجی HTML از اسکریپت — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۲۹ (۱۶۹۵ تست سبز؛ بخش‌های %% و متن % و کد و خروجی هر بخش و نمودار SVG درون‌خطی، گزینه‌های outputDir/showCode/evalCode/codeToEvaluate/title و صورت ساختاری، خطای اجرا در بخش خودش و توقف ارزیابی؛ شمار builtinها ۶۵۶)
- [x] ابزار: profiler گرافیکی SVG و flame graph — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۰ (۱۷۰۰ تست سبز؛ لبه‌های فراخوانی والد/فرزند در پروفایلر و profileflame با پهنای سهم زمان و ژرفای پشته و ریشهٔ all و نشانهٔ recursive، profile('flame',...) و CallTree در profile('info')؛ شمار builtinها ۶۵۷)
- [x] ابزار: parallel parfor سریالی با معنای درست — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۱ (۱۷۰۷ تست سبز؛ اجرای سریالی به ترتیب اندیس با وارسی ایستای طبقه‌بندی متلب: برش A(i)/A(:,i)/C{i} و متغیر کاهشی و موقت و پخشی، وابستگی A(i-1) و اندیس ثابت و خواندن پیش از مقداردهی خطاست، صورت worker و بازهٔ صحیح پیاپی و بازگردانی متغیر حلقه؛ min/max دوورودی عنصری هم در راه آمد)
- [x] ابزار: gpuArray پایه با برگشت به CPU — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۲ (۱۷۱۱ تست سبز؛ نوع در عملگر/اندیس/الحاق/ترانهاده و builtinهای عنصری و کاهشی می‌ماند، gather آرایهٔ ساده، existsOnGPU/classUnderlying و zeros با 'gpuArray'، gpuDeviceCount صفر و gpuDevice برگشت CPU صادقانه، ذخیرهٔ .mat؛ شمار builtinها ۶۶۳)
- [x] مستندات: راهنمای مهاجرت از متلب به تراز — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۳ (۱۷۱۲ تست سبز؛ MIGRATION-fa.md با تفاوت‌های مستند D01 تا D18 و گام‌های مهاجرت و چک‌لیست، ۷ بلوک taraz اجراشدنی که تست همه را اجرا می‌کند)
- [x] مستندات: مثال‌های حل‌شدهٔ تحقیق در عملیات فصل‌به‌فصل — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۴ (۱۷۱۳ تست سبز؛ OR-EXAMPLES-fa.md با ۱۴ فصل از LP تا مسیریابی خودرو، ۱۸ بلوک taraz با assert پاسخ دست‌حساب‌شده که تست همه را اجرا می‌کند)
- [x] تست فازی: fuzz تجزیه‌گر با ورودی تصادفی بذردار — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۵ (۱۷۱۶ تست سبز؛ fuzz_parser.py با سه خانوادهٔ سوپ نشانه‌ای و جهش قطعهٔ معتبر و نویسهٔ خام، هر شکست فقط خطای زبان؛ سه شکاف واقعی بسته شد: خواندن پس از پایان ورودی، @ بی‌نام و پارامتر بی‌نام نامعتبر، و تودرتویی عمیق عبارت/بلوک و زنجیرهٔ تخت ۲۰۰۰تایی با خطای فارسی پاک)
- [x] تست تفاضلی: مقایسهٔ خودکار با مقادیر مرجع ثبت‌شده — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۶ (۱۷۲۱ تست سبز؛ differential.py و reference_cases.json با ۶۰ مقدار دست‌حساب/جدولی و یادداشت منشأ هر یک، گزارش اختلاف با شناسهٔ مورد؛ در راه دو ناسازگاری واقعی بسته شد: اولویت توان بر منفی یکانی ‎-2^2=-4‎ و سایه‌کردن builtin با متغیر هم‌نام در اندیس، با نگه‌داشتن true(m,n) و nargin(@f) درون تابع)
- [x] سرعت: کش AST و محک تازهٔ حلقه و فراخوانی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۷ (۱۷۲۶ تست سبز؛ parse_source با کش LRU محدود ۲۵۶ ورودی و سقف اندازهٔ منبع و خطای تجزیهٔ بی‌کش، مسیرهای run_source/eval/run/publish/فایل/شرط dbstop از کش و REPL بیرون از کش برای معنای بازتعریف، builtin تازهٔ astcache با help و آمار hit/miss/eviction؛ bench یازده مورد با فراخوانی builtin در حلقه و اجرای تکراری برنامهٔ کوچک؛ تجزیهٔ منبع ۲۰۰خطی تازه ۱۳٫۳ms و کش‌شده ۰٫۰۰۰۳۶ms میانهٔ سنجیده، اجرا همچنان غالب است؛ شمار builtinها ۶۶۴ و نسخه 1.26.0)
- [x] سازگاری متلب: خواندن فایل .mlx و .fig پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۸ (۱۷۳۱ تست سبز؛ run('x.mlx') و mlxcode پاراگراف‌های سبک code از matlab/document.xml در بستهٔ zip را می‌خوانند و متن روایی اجرا نمی‌شود، savefig/openfig قالب TARAZ-FIG با بازگشت دقیق پنل و سری و عنوان و راهنما، openfig فایل .fig متلب با قالب MAT قدیمی را از درخت hgS می‌خواند (axes و سری خطی و عنوان و برچسب) و HDF5 نسخهٔ 7.3 را صریح گزارش می‌کند؛ شمار builtinها ۶۶۷ و نسخه 1.27.0)

### گسترش صف ۳ — ۲۰۲۶-۱۲-۲۲ (فاز ۱۱۰، کمتر از ۳۰ مورد مانده بود)
- [x] زبان: عملگرهای بیتی bitand/bitor/bitxor/bitshift و dec2bin/bin2dec — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۳۹ (۱۷۳۷ تست سبز؛ bitand/bitor/bitxor/bitcmp/bitget/bitset/bitshift عنصربه‌عنصر با پخش ضمنی، double بی‌نوع uint64 و نوع فرضی uint8..int64 با پهنا و علامت و شیفت راست حسابی برای علامت‌دار، dec2bin/bin2dec/dec2hex/hex2dec/dec2base/base2dec مبنای ۲ تا ۳۶ با ستون سلولی برای چند مقدار؛ شمار builtinها ۶۸۰ و نسخه 1.28.0)
- [x] زبان: توابع رشتهٔ regexp/regexprep پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۰ (۱۷۴۴ تست سبز؛ regexp/regexpi با مشخصه‌های خروجی match/tokens/tokenExtents/matchExtents/start/end/split/names و ترکیب چندخروجی و once/ignorecase/dotall/lineanchors و گروه نام‌دار و کلاس POSIX و لنگر کلمه، regexprep با $1..$n و ${name} و preservecase، regexptranslate escape/wildcard؛ شمار builtinها ۶۸۴ و نسخه 1.29.0)
- [x] زبان: struct2cell/cell2struct و نام فیلد پویا در همهٔ مسیرها — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۱ (۱۷۵۰ تست سبز؛ struct2cell فیلدها را در بُعد نخست می‌نشاند (تکی Fx1، 1xN ‏FxN، Mx1 ‏FxM و MxN با هر دو بُعد >1 خطای صریح سلول سه‌بعدی)، cell2struct با dim=1/2 وارونهٔ آن است و نام تکراری/ناهم‌شمار خطاست؛ نام فیلد پویا s.(expr) در خواندن و نوشتن و فهرست چندمقداری و [s.(f)] و {s.(f)} و ویژگی و متد شیء با تست قفل شد؛ شمار builtinها ۶۸۶ و نسخه 1.30.0)
- [x] زبان: onCleanup و کلاس handle با delete — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۲ (۱۷۵۹ تست سبز؛ onCleanup کار را دقیقاً یک بار هنگام نابودی اجرا می‌کند (clear آخرین ارجاع، خروج تابع حتی با خطا، بازانتساب، delete(c)؛ نام مستعار و بازگشت از تابع زنده نگه می‌دارند)، متد delete کلاس handle با delete(obj) و خروج دامنهٔ محلی برنگشته صدا زده می‌شود و پس از آن isvalid نادرست و دسترسی ویژگی/متد خطاست، handle پاس‌شده به تابع با رهاکردن پارامتر نمی‌میرد؛ clear/clearvars در اسکریپت با صورت فرمان و تابع و -except و گزینه‌های all/global/functions/classes/import؛ شمار builtinها ۶۸۹ و نسخه 1.31.0)
- [x] زبان: متدهای subsref/subsasgn سفارشی در classdef — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۳ (۱۷۶۴ تست سبز؛ زنجیرهٔ کامل obj.x(2).y و obj.m(args) و obj{1} در یک فراخوانی subsref با آرایهٔ ساختار s از type/subs و ':' به‌صورت ':'، مقداردهی obj.x=v و obj(1)=v و obj{1}=v در یک فراخوانی subsasgn با بازگشت شیء به‌روز، اندیس‌گذاری درون متدهای خود کلاس از overload می‌گذرد، builtin('subsref'/'subsasgn') معنای پیش‌فرض را اجرا می‌کند و فراخوانی صریح subsref(obj,s) مستقیم است؛ شمار builtinها ۶۹۰ و نسخه 1.32.0)
- [x] زبان: property validation با {mustBe*} در classdef — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۴ (۱۷۷۰ تست سبز؛ {mustBePositive, mustBeInteger} و mustBeMember/mustBeInRange با نام ویژگی و اعتبارسنج سفارشی تابع کاربر که با error رد می‌کند، روی مقداردهی و مقداردهی اندیسی و set ویژگی Dependent و پیش‌فرض و Constant و پیش‌فرض نوع‌دار ناقض خودش، بازتعریف زیرکلاس قاعدهٔ والد را جایگزین می‌کند؛ mustBeNonNan/mustBeNonzero/mustBeScalarOrEmpty/mustBeVector/mustBeTextScalar/mustBeNumericOrLogical/mustBeNonmissing/mustBeA به arguments هم آمدند و تبدیل char↔string ویژگی درست شد؛ شمار builtinها ۶۹۰)
- [x] عددی: chebfun-مانند تقریب چبیشف polyfit چبیشف و chebpol — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۵ (۱۷۷۵ تست سبز؛ chebfun تطبیقی با دوبرابرشدن درجه و DCT-I روی نقطه‌های چبیشف–لوباتو و برش دم، f(x) با Clenshaw و sum/mean انتگرال دقیق از ضرایب و diff/cumsum به‌صورت chebfun و length و Domain/Coefficients/Degree فقط‌خواندنی و صورت 'coeffs' و درجهٔ ثابت، تابع ناهموار تا درجهٔ 8192 خطای صریح؛ chebfit کمترین مربعات با [c, dom] و chebval و chebpol ‏T_n؛ ذخیرهٔ .mat هم آمد؛ شمار builtinها ۶۹۰ به ۶۹۴)
- [x] عددی: انتگرال سه‌گانه integral3 و quad3d پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۶ (۱۷۸۰ تست سبز؛ integral3 با ymin/ymax تابعی از x و zmin/zmax تابعی از (x,y) و Method خودکار/کاشی‌بندی/تودرتو و AbsTol/RelTol و quad3d متناهی با MaxFunEvals؛ حد نامتناهی با پنل‌های گاوس–لژاندر تانسوری روی مکعب واحد تبدیل‌یافته و ارزیابی برداری، چون گاوس–کرونرود تودرتو حدود یک میلیون فراخوانی اسکالر می‌خواست و ۲۷ ثانیه طول کشید؛ حجم چهاروجهی 1/6 و انتگرال اکتانت نمایی ۱ سنجیده شد؛ شمار builtinها ۶۹۴ به ۶۹۶)
- [x] عددی: معادلهٔ دیفرانسیل جزئی بیضوی elliptic PDE شبکه‌ای پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۷ (۱۷۸۵ تست سبز؛ ellipticpde معادلهٔ ‎-div(a grad u)+c u=f‎ روی مستطیل با شرط دیریکله را به تفاضل متناهی پنج‌نقطه‌ای و حل تنک مستقیم می‌حلد، f و g و ضریب‌ها اسکالر/دستگیرهٔ @(x,y)/ماتریس شبکه و g ساختار left/right/bottom/top هم می‌شود، گزینه‌های Coefficient مثبت و Reaction نامنفی و خروجی [u,x,y,info] با residual؛ جواب ساخته‌شدهٔ sin(pi x)sin(pi y) خطای 2e-4 روی شبکهٔ ۶۵ و نسبت همگرایی مرتبهٔ دوم ۴ سنجیده شد؛ شمار builtinها ۶۹۶ به ۶۹۷ و نسخه 1.36.0)
- [x] عددی: بهینه‌سازی چندهدفهٔ pareto با gamultiobj پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۸ (۱۷۸۹ تست سبز؛ gamultiobj با NSGA-II کامل: مرتب‌سازی نامسلط و فاصلهٔ ازدحام و تورنمنت دودویی و نخبه‌گرایی کنترل‌شده با سقف ParetoFraction و سلطهٔ قیدی برای قید خطی/غیرخطی، گزینه‌ها از gaoptimset با ParetoFraction تازه و تکرارپذیری rng؛ جبههٔ Schaffer ‏[x^2,(x-2)^2] روی [0,2] با ۱۴ نقطهٔ نامسلط و پوشش دو سر جبهه سنجیده شد؛ شمار builtinها ۶۹۷ به ۶۹۸ و نسخه 1.37.0)
- [x] عددی: برنامه‌ریزی درجهٔ دوم quadprog پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۴۹ (۱۷۹۴ تست سبز؛ quadprog کامل با قید نامساوی/برابری/کران و x0 و optimset و صورت problem struct، شدنی‌بودن و بی‌کرانی H نیمه‌معین مثبت با LP دقیق (exitflag ‎-2/‎-3 و x تهی) و حل SLSQP با گرادیان تحلیلی و صیقل KKT مجموعهٔ فعال و lambda با علامت متلب از NNLS روی قیدهای فعال، H نامعین کمینهٔ محلی از x0؛ مثال مستندات متلب x=[2/3;4/3] و fval=-74/9 و lambda=[28/9;4/9;0] دقیق سنجیده شد؛ شمار builtinها ۶۹۸ به ۶۹۹ و نسخه 1.38.0)
- [x] عددی: کمترین مربعات مقید lsqlin و nnls — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۰ (۱۷۹۹ تست سبز؛ lsqlin با قید خطی/برابری/کران و صورت problem struct و exitflag ‏-2 برای ناشدنی و lambda ضریب‌های KKT، lsqnonneg و نام دیگرش nnls با Lawson-Hanson و lambda کران؛ شمار builtinها ۷۰۲)
- [x] عددی: فیلتر کالمن kalman و تخمین حالت پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۱ (۱۸۰۴ تست سبز؛ kalman با مدل A/C/Q/R و ورودی کنترل B/u و x0/P0 و خروجی [xhat,P,K,innov] با صفحه‌های کوواریانس و بهرهٔ حالت ماندگار بی‌y، kalmansmooth هموارساز RTS با [xs,Ps,xhat,P]؛ شمار builtinها ۷۰۴)
- [x] عددی: تبدیل موجک dwt و idwt پایه (haar/db2) — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۲ (۱۸۰۹ تست سبز؛ dwt/idwt تک‌سطحی با بسط متقارن whole-point و شمار ضریب floor((n+lf-1)/2) و بازسازی دقیق برای طول زوج و فرد با L، فیلتر دلخواه LoD/HiD و LoR/HiR و wfilters با جفت 'd'/'r'، بردار با جهت ماندگار و ستون‌های ماتریس جدا؛ شمار builtinها ۷۰۷)
- [x] عددی: پردازش تصویر پایه imread/imwrite خاکستری و imfilter — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۳ (۱۸۱۴ تست سبز؛ imread با تشخیص قالب از جادوی فایل برای PGM/PPM و BMP بی‌فشرده و PNG خاکستری/رنگی ۸ و ۱۶ بیتی و تبدیل رنگ با روشنایی BT.601، imwrite در pgm/ppm/bmp/png با مقیاس [0,1] در 255، imfilter همبستگی پیش‌فرض و conv و same/full و پد صفر/replicate/symmetric/circular/عددی؛ شمار builtinها ۷۱۰)
- [x] آمار: رگرسیون ریج و لاسو ridge/lasso پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۴ (۱۸۱۹ تست سبز؛ ridge با عرض از مبدأ بی‌جریمه و استانداردسازی پیش‌فرض و بردار جریمه، lasso/الاستیک‌نت با نزول مختصاتی و شروع گرم و FitInfo و مسیر lambda پیش‌فرض صدتایی؛ شمار builtinها ۷۱۲)
- [x] آمار: تحلیل عاملی factoran و چرخش varimax پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۵ (۱۸۲۳ تست سبز؛ factoran بیشینهٔ درست‌نمایی با EM و psi و stats نسبت درست‌نمایی و نمرهٔ عاملی، rotatefactors چرخش زوجی کایزر varimax/quartimax با نرمال‌سازی سطری؛ شمار builtinها ۷۱۴)
- [x] آمار: مدل خطی آمیختهٔ تصادفی سادهٔ یک‌طرفه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۶ (۱۸۲۷ تست سبز؛ fitlme عرض از مبدأ تصادفی گروهی با REML پیش‌فرض و ML و پروفایل نسبت واریانس و مرز Tau=0 دقیق و BLUP و ICC و AIC/BIC و برچسب عددی/سلولی؛ شمار builtinها ۷۱۵)
- [x] آمار: آزمون‌های چندمقایسه‌ای multcompare و Tukey — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۷ (۱۸۳۱ تست سبز؛ multcompare روی stats خروجی anova1 و anova2 با Estimate و CTypeهای tukey-kramer و bonferroni و dunn-sidak و lsd و scheffe و بازهٔ هم‌زمان و p تعدیل‌شده؛ شمار builtinها ۷۱۶)
- [x] آمار: بقا: kaplan-meier و coxph پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۸ (۱۸۳۵ تست سبز؛ kmfit کاپلان-مایر با خطای گرین‌وود و نوار log-log و میانه، coxphfit مخاطرهٔ متناسب کاکس با درست‌نمایی جزئی Breslow و مخاطرهٔ تجمعی پایه و HR با بازه؛ شمار builtinها ۷۱۸)
- [x] آمار: زنجیرهٔ مارکوف dtmc و توزیع ایستا — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۵۹ (۱۸۳۹ تست سبز؛ dtmc با وارسی تصادفی سطری و StateNames، asymptotics توزیع ایستای یکتا با خطای صریح چند ردهٔ بازگشتی، classify(mc) رده‌های ارتباطی و بازگشتی/گذرا/جاذب، isergodic تحویل‌ناپذیر و بی‌دوره، simulate مسیر numSteps+1 حالته از جریان rng، mfpt از ماتریس بنیادی؛ شمار builtinها ۷۲۳)
- [x] صنایع: برنامه‌ریزی ظرفیت خشن RCCP و CRP پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۰ (۱۸۴۲ تست سبز؛ rccp با load=bill'*mps و ظرفیت اسکالر/بردار هر مرکز/ماتریس و Efficiency، crp با routing و offset دوره‌ای و Setup هر سفارش و بار پیش از افق در دورهٔ ۱ با گزارش PreHorizonLoad، هر دو با util و overload و info اوج بهره‌برداری و شدنی‌بودن؛ شمار builtinها ۷۲۵)
- [x] صنایع: مدل اقتصادی تولید با چند محصول و راه‌اندازی ELSP — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۱ (۱۸۴۴ تست سبز؛ elsp با سه سیاست common چرخهٔ مشترک و independent کران پایین EPQ هر کالا و rotation با SetupTime و قید جاگرفتن راه‌اندازی، info با بهره‌برداری مجموع d./p و شدنی‌بودن؛ شمار builtinها ۷۲۶)
- [x] صنایع: زمان‌بندی job shop با قاعدهٔ dispatch و گانت — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۲ (۱۸۴۶ تست سبز؛ jobshop با ماتریس کار×عملیات machines/times و هشت قاعدهٔ spt/lpt/fifo/mor/mwr/lwr/edd/slack و Due و Release، sched به ترتیب شروع و گانت متنی هر ماشین و info با Completion و MachineUtil و دیرکردها؛ شمار builtinها ۷۲۷)
- [x] صنایع: تعادل خط با زمان‌های تصادفی و شبیه‌سازی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۳ (۱۸۴۸ تست سبز؛ slinebal تعادل RPW روی mu یا Assign داده‌شده و شبیه‌سازی چرخهٔ هم‌گام از جریان rng با توزیع normal بریده و lognormal هم‌گشتاور، overload هر ایستگاه و سطح خدمت و نرخ تولید و کارایی؛ sigma صفر خط قطعی را عیناً می‌دهد؛ شمار builtinها ۷۲۸)
- [x] صنایع: مدل موجودی چندپله‌ای زنجیرهٔ تأمین پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۴ (۱۸۵۰ تست سبز؛ multiechelon موجودی پایهٔ اشلونی کلارک–اسکارف سری با Lambda تجمعی و Service/Z و Review، موجودی نصبی هر پله و هزینهٔ نگهداری اشلونی و موجودی در راه؛ شمار builtinها ۷۲۹)
- [x] صنایع: قیمت‌گذاری پویا و overbooking هتل/پرواز — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۵ (۱۸۵۲ تست سبز؛ dynprice برنامه‌ریزی پویای دقیق افق محدود با سیاست قیمت هر دوره/ظرفیت و BidPrice، و با ShowProb/DeniedCost حد رزرو بیش‌فروش بهینه؛ شمار builtinها ۷۳۰)
- [x] صنایع: تحلیل صف شبکهٔ باز با چند کلاس مشتری BCMP — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۶ (۱۸۵۴ تست سبز؛ bcmp شبکهٔ باز چندکلاسهٔ فرم حاصل‌ضربی با گره‌های FCFS/PS/IS/LCFS-PR و چندسرور در FCFS و معادلات ترافیک هر کلاس؛ شمار builtinها ۷۳۱)
- [x] صنایع: نگهداری پیش‌بینانه با مدل PHM و آستانهٔ هزینه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۷ (۱۸۵۶ تست سبز؛ phm مخاطرهٔ متناسب پایهٔ Weibull با درست‌نمایی بیشینه و سانسور، phmpolicy آستانهٔ تعویض سنی بهینهٔ هزینه با T=Inf وقتی پیشگیرانه نمی‌صرفد؛ شمار builtinها ۷۳۳)
- [x] صنایع: طراحی شبکهٔ لجستیک با هزینهٔ ثابت facility location — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۸ (۱۸۵۸ تست سبز؛ facloc حل دقیق برنامهٔ دودویی با Demand و Capacity و MaxOpen و تک‌منبعی هر مشتری و info هزینهٔ ثابت/خدمت و بار و بهره‌برداری؛ شمار builtinها ۷۳۴)
- [x] صنایع: شبیه‌سازی عامل‌محور سادهٔ انبار و سفارش‌دهی — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۶۹ (۱۸۶۰ تست سبز؛ agentsim عامل‌های خرده‌فروش با سیاست order-up-to/reorder-point و عامل انبار با موجودی محدود و صف FIFO پس‌افت و تقاضای پواسون/نرمال/ثابت از جریان rng و نرخ پرشدن و هزینه‌ها؛ شمار builtinها ۷۳۵)
- [x] ابزار: خروجی PDF نمودار و گزارش از اسکریپت — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۷۰ (۱۸۶۲ تست سبز؛ saveas/exportgraphics/print با '-dpdf' نمودار برداری یک‌صفحه‌ای و publish با format='pdf' گزارش A4 چندصفحه‌ای با نمودار برداری، بی‌وابستگی تازه و با راستی‌آزمایی مستقل pdfinfo/pdftotext؛ متن غیرلاتین در PDF علامت ? می‌شود و تفاوت D19 ثبت شد)
- [x] ابزار: خواندن/نوشتن XML و YAML پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۷۱ (۱۸۶۴ تست سبز؛ xmlread ساختار DOM و xmlwrite با RootName، readstruct/writestruct برای xml/json/yaml بر حسب پسوند، yamlencode/yamldecode با نگاشت و فهرست و flow و بلوک متنی و خطای صریح لنگر، وارسی دوجهته با PyYAML؛ شمار builtinها ۷۴۱)
- [x] ابزار: اتصال HTTP با webread/webwrite پایه — تمام ۲۰۲۶-۱۲-۲۲، فاز ۱۷۲ (webread با پرس‌وجو و weboptions و پاسخ JSON ساختاری و متن رشته‌ای، webwrite فرم و JSON، HeaderFields و Timeout و Basic و RequestMethod، پروکسی محیط برای دوردست و دورزدن localhost، سنجش با سرور محلی ThreadingHTTPServer؛ شمار builtinهای هسته ۷۴۴)
- [ ] ابزار: تایمر timer و رویداد دوره‌ای در REPL
- [ ] ابزار: بسته‌بندی toolbox با فهرست تابع و نسخه
- [ ] مستندات: راهنمای تبدیل کد متلب فصل‌به‌فصل با مثال اجراشدنی
- [ ] مستندات: مرجع فرمول‌های صنایع در DOCS با مثال هر فرمول
- [ ] تست فازی: fuzz اسکریپت کامل با دستورهای تصادفی بذردار
- [ ] تست عملکرد: محک رگرسیون سرعت با آستانهٔ هشدار
- [ ] سرعت: کش فراخوانی builtin و محک تازه
- [ ] سازگاری متلب: خواندن فایل .m با ادامهٔ خط و بلوک %{ %} کامل
- [ ] سازگاری متلب: فراخوانی تابع با آرگومان نام‌دار name=value
- [ ] زبان: جدول زمانی timetable با synchronize و withtol
- [ ] عددی: حل دستگاه تنک با spsolve و تجزیهٔ ilu پایه
- [ ] عددی: موجک چندسطحی wavedec/waverec و ضرایب جزئیات هر سطح
- [ ] عددی: تغییر اندازهٔ تصویر imresize و چرخش imrotate خاکستری
- [ ] عددی: هسته‌های آمادهٔ fspecial و لبه‌یابی imgradient و آستانهٔ otsu
- [ ] عددی: پاسخ پله و ضربهٔ سامانهٔ خطی stepinfo و lsim و impulse
- [ ] عددی: تابع تبدیل tf و نمودار bode و nyquist و حاشیهٔ پایداری margin
- [ ] عددی: معادلهٔ لیاپانوف lyap و dlyap و ریکاتی care و dare
- [ ] عددی: جایابی قطب place و acker و تنظیم‌گر lqr
- [ ] آمار: همبستگی کانونی canoncorr با آزمون بارتلت
- [ ] آمار: رگرسیون گام‌به‌گام stepwise و رگرسیون استوار robustfit
- [ ] آمار: برازش غیرخطی nlinfit با فاصلهٔ اطمینان nlparci
- [ ] آمار: مدل واریانس ناهمسان garch پایه و پیش‌بینی نوسان
- [ ] آمار: مدل پنهان مارکوف hmm با viterbi و baum-welch پایه
- [ ] آمار: رگرسیون سانسورشدهٔ tobit و برآورد بیشینهٔ درست‌نمایی
- [ ] آمار: هموارسازی اسپلاین csaps و پارامتر هموارسازی
- [ ] عددی: مثلث‌بندی delaunay و نمودار voronoi و پوستهٔ محدب convhull
- [ ] عددی: چندضلعی polyshape با مساحت و اشتراک و اجتماع پایه
- [ ] صنایع: مرکزیت گراف centrality و مؤلفه‌های همبند conncomp
- [ ] صنایع: درخت پوشای کمینه minspantree و مرتب‌سازی توپولوژیک toposort
- [ ] زبان: گسسته‌سازی discretize و خلاصهٔ گروهی groupsummary
- [ ] صنایع: برنامه‌ریزی تولید ادغامی با نیروی کار و اضافه‌کاری
- [ ] صنایع: مدل اندازهٔ دستهٔ capacitated با زمان راه‌اندازی CLSP
- [ ] صنایع: زمان‌بندی پروژه با منابع محدود RCPSP و قاعدهٔ اولویت
- [ ] صنایع: مسیریابی وسیلهٔ نقلیه با پنجرهٔ زمانی VRPTW پایه
- [ ] صنایع: تحلیل حساسیت LP با قیمت سایه و بازهٔ مجاز ضریب‌ها
- [ ] صنایع: شبیه‌سازی صف با اولویت و preemption و آمار هر کلاس
- [ ] صنایع: مدل موجودی با تقاضای فصلی و پیش‌بینی و نقطهٔ سفارش پویا
- [ ] صنایع: کنترل کیفیت چندمتغیرهٔ Hotelling با فاز یک و دو
- [ ] صنایع: طراحی آزمایش تاگوچی با آرایهٔ متعامد و نسبت S/N
- [ ] ابزار: خواندن و نوشتن فایل صوتی wav با audioread و audiowrite
- [ ] ابزار: فشرده‌سازی zip و unzip و tar و untar پایه
- [ ] ابزار: هش فایل و رشته با md5 و sha256 و crc32
- [ ] ابزار: تقویم و تعطیلات کاری با busday و افزودن روز کاری
- [ ] زبان: نوع دادهٔ dictionary با کلید و مقدار و پیمایش
- [ ] زبان: اعتبارسنجی آرگومان با arguments و اندازه و کلاس دقیق‌تر
- [ ] زبان: تابع محلی در اسکریپت و دسترسی به متغیر اسکریپت
- [ ] سازگاری متلب: عملگرهای جدول و join و innerjoin و outerjoin
- [ ] سازگاری متلب: رشتهٔ string با توابع contains و replace و split کامل
- [ ] تست فازی: fuzz عددی توابع آماری با ورودی مرزی بذردار
- [ ] تست تفاضلی: گسترش مرجع دست‌حساب به آمار و بهینه‌سازی
- [ ] سرعت: برداری‌سازی حلقهٔ imfilter و محک تصویر بزرگ
- [ ] سرعت: پروفایل حافظهٔ ماتریس بزرگ و گزارش تخصیص
- [ ] مستندات: راهنمای جعبه‌ابزار صنایع با مثال حل‌شدهٔ هر تابع
- [ ] مستندات: دفتر خطاهای رایج و پیام خطای فارسی با راه‌حل
- [ ] عددی: انتگرال‌گیری مونت‌کارلو با نمونه‌برداری اهمیت و واریانس کاهیده

## کمپین صد فازی ۱۷۱ تا ۲۷۰ (دستور ۲۰۲۶-۱۲-۲۲ ۱۲:۰۵)
هدف: پختگی انتشار v1 alpha (ALPHA-fa.md). هر فاز کامیت و پوش جدا.
- [ ] عددی: انتگرال خطی و سطحی با quad2d و integral2
- [ ] عددی: ریشه‌یابی چندجمله‌ای roots و companion و poly
- [ ] عددی: تجزیهٔ schur و hess و balance
- [ ] عددی: ماتریس‌های خاص gallery و hadamard و pascal و magic
- [ ] عددی: حل کمترین مربعات lscov و lsqnonneg تعمیم‌یافته
- [ ] آمار: تحلیل مؤلفهٔ اصلی pca با واریانس تبیین‌شده
- [ ] آمار: خوشه‌بندی kmeans با چند شروع و سیلوئت
- [ ] آمار: رگرسیون لجستیک glmfit دوجمله‌ای با انحراف
- [ ] آمار: تحلیل بقا kaplan-meier و logrank
- [ ] آمار: آزمون کولموگوروف kstest و kstest2
- [ ] سیگنال: طراحی فیلتر butter و cheby1 و freqz
- [ ] سیگنال: طیف‌نگار spectrogram و pwelch
- [ ] سیگنال: همبستگی متقابل xcorr و کانولوشن دوبعدی conv2
- [ ] کنترل: پاسخ فرکانسی bode با حاشیهٔ بهره و فاز
- [ ] کنترل: شبیه‌سازی lsim و step و impulse سامانهٔ خطی
- [ ] صنایع: برنامه‌ریزی خطی چندهدفه با روش اپسیلون‌قید
- [ ] صنایع: تحلیل پوششی داده‌ها dea با مدل CCR و BCC
- [ ] صنایع: زمان‌بندی flowshop با neh و cds
- [ ] صنایع: مسیریابی وسیلهٔ نقلیه vrp با صرفه‌جویی کلارک-رایت
- [ ] صنایع: موجودی چندسطحی با سیاست echelon
- [ ] صنایع: صف اولویت‌دار با preemption و آمار هر کلاس
- [ ] صنایع: نگهداری پیشگیرانه با سن و هزینهٔ بهینهٔ بازرسی
- [ ] صنایع: طراحی آزمایش تاگوچی با آرایهٔ متعامد
- [ ] صنایع: کنترل کیفیت چندمتغیرهٔ Hotelling T2 فاز یک و دو
- [ ] ابزار: خواندن و نوشتن wav با audioread و audiowrite
- [ ] ابزار: فشرده‌سازی zip و unzip و tar و untar
- [ ] ابزار: هش md5 و sha256 و crc32 رشته و فایل
- [ ] ابزار: تقویم کاری busday و افزودن روز کاری
- [ ] زبان: گسسته‌سازی discretize و groupsummary
- [ ] زبان: مرتب‌سازی جدول sortrows و join و innerjoin
- [ ] مستندات: مرجع فرمول‌های صنایع با مثال هر فرمول
- [ ] مستندات: دفتر خطاهای رایج با راه‌حل
- [ ] تست: فاز عددی توابع آماری با ورودی مرزی بذردار
- [ ] تست: گسترش مرجع تفاضلی به آمار و بهینه‌سازی
- [ ] سرعت: برداری‌سازی imfilter و محک تصویر بزرگ
- [ ] عددی: مثلث‌بندی delaunay و voronoi و convhull
- [ ] عددی: چندضلعی polyshape با مساحت و اشتراک
- [ ] صنایع: مرکزیت گراف centrality و conncomp
- [ ] صنایع: درخت پوشای کمینه minspantree و toposort
- [ ] آمار: همبستگی کانونی canoncorr با آزمون بارتلت
- [ ] آمار: رگرسیون گام‌به‌گام stepwise و robustfit
- [ ] آمار: برازش غیرخطی nlinfit با nlparci
- [ ] آمار: مدل پنهان مارکوف hmm با viterbi
- [ ] عددی: موجک wavedec و waverec چندسطحی

## نتیجهٔ کمپین ۱۷۱ تا ۲۷۰
- [x] هر صد فاز کمپین ساخته و تست شد؛ موارد صف قدیمی متناظر در ماژول‌های ext_phase پوشیده‌اند و صف باقی‌مانده برای فازهای ۲۷۱ به بعد است.

## نتیجهٔ کمپین دوم ۲۷۱ تا ۳۷۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر صد فاز ساخته و تست شد؛ موضوع‌های تکراری با گونهٔ قوی‌تر و متمایز همان حوزه جایگزین شدند تا تکرار نباشد.
- [x] یکپارچه‌سازی: ۱۰۰ تست افزونهٔ کمپین سبز، سوئیت هسته ۱۸۶۶ تست سبز، ۱۱۱۵ تابع داخلی.
- کمپین سوم ۳۷۱ تا ۴۷۰ بی‌درنگ آغاز می‌شود (نقشه: CAMPAIGNS-fa.md).

## نتیجهٔ کمپین سوم ۳۷۱ تا ۴۷۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر صد فاز ساخته و تست شد؛ یکپارچه‌سازی سبز، ۱۲۱۶ تابع داخلی.
- کمپین چهارم ۴۷۱ تا ۵۷۰ بی‌درنگ آغاز می‌شود.

## نتیجهٔ کمپین چهارم ۴۷۱ تا ۵۷۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر صد فاز ساخته و تست شد؛ یکپارچه‌سازی سبز، ۱۳۱۷ تابع داخلی.
- کمپین پنجم ۵۷۱ تا ۶۷۰ بی‌درنگ آغاز می‌شود.

## نتیجهٔ کمپین پنجم ۵۷۱ تا ۶۷۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر صد فاز ساخته و تست شد؛ یکپارچه‌سازی سبز، ۱۵۲۴ تابع داخلی.
- کمپین ششم ۶۷۱ تا ۷۷۰ بی‌درنگ آغاز می‌شود.

## نتیجهٔ کمپین ششم ۶۷۱ تا ۷۷۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر صد فاز ساخته و تست شد؛ یکپارچه‌سازی سبز، ۱۶۲۵ تابع داخلی.
- کمپین هفتم ۷۷۱ تا ۸۷۰ بی‌درنگ آغاز می‌شود.

## نتیجهٔ کمپین هفتم ۷۷۱ تا ۸۷۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر صد فاز ساخته و تست شد؛ یکپارچه‌سازی سبز، ۱۷۳۸ تابع داخلی.
- کمپین هشتم ۸۷۱ تا ۹۷۰ بی‌درنگ آغاز می‌شود.

## نتیجهٔ کمپین هشتم ۸۷۱ تا ۹۷۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر صد فاز ساخته و تست شد؛ یکپارچه‌سازی سبز، ۱۸۴۳ تابع داخلی، مرجع انگلیسی توابع ساخته شد.
- کمپین نهم ۹۷۱ تا ۱۰۰۰ (یکپارچه‌سازی نهایی و انتشار v1 alpha) بی‌درنگ آغاز می‌شود.

## نتیجهٔ کمپین نهم ۹۷۱ تا ۱۰۰۰ (۲۰۲۶-۱۲-۲۲)
- [x] هر سی فاز ساخته و تست شد؛ یکپارچه‌سازی سبز، ۱۸۷۳ تابع داخلی، نسخهٔ 2.0.0-alpha.1.
- فاز ۱۰۰۰ از ۱۰۰۰ کامل است. مانده‌های بیرونی: اسکریپت درسی واقعی وفا، آزمون نصب ویندوز، انتشار PyPI، ریپوی مستقل taraz.

## برنامهٔ دوم (PLAN-2-fa.md، از ۲۰۲۶-۱۲-۲۲ ۱۷:۱۴)
- [x] گام ۱ محور ۱: اعتبارسنجی NIST StRD (لانگلی+فیلیپ) و اصلاح polyfit/_ols — شاهد: فیلیپ polyfit از LRE≈۰ به ۱۳٫۰۶، فیلیپ regress از ردشدن به ۷٫۶۰، لانگلی ۱۱٫۰۷؛ هسته ۱۸۶۶ + اعتبارسنجی ۵ تست سبز.
- [x] گام ۲ محور ۱: سیزده مجموعهٔ دیگر StRD (مجموع ۱۵) و اصلاح جابه‌جایی ثابت در mean/var/std/acf/anova — شاهد: SmLs07 SSB از LRE ‏۲٫۷۱ به ۴٫۰۳ (سقف دادهٔ double)، NumAcc4 میانگین دقیق؛ هسته ۱۸۶۶ + اعتبارسنجی ۱۷ سبز.
- [ ] محور ۱ ادامه: پیکرهٔ اسکریپت واقعی بیرونی با نرخ قبولی عددی — اجازهٔ وفا ۲۰۲۶-۱۲-۲۲ ۱۷:۴۲ ثبت شد (PLAN-2-fa.md)؛ اجرا جدا و با بازبینی پیش از اجرا.
- [ ] محور ۲: نصب واقعی ویندوز/PyPI/ریپوی مستقل — نیازمند حساب و ماشین وفا.
- [x] گام ۴ محور ۱: چهار مجموعهٔ NLS دشواری بالاتر StRD (BoxBOD/Rat42/MGH09/MGH10، مجموع ۲۳) — شاهد: کمینهٔ LRE ضرایب بدترین شروع ۸٫۱۵/۹٫۲۱/۷٫۳۲/۸٫۷۸، بی‌تغییر حل‌گر؛ هسته ۱۸۶۶ + اعتبارسنجی ۲۷ سبز. اجرای پیکرهٔ PDE کلون‌شده در حلقهٔ جدا به وارسی خطر خورد؛ منتظر گفت‌وگوی اصلی.
