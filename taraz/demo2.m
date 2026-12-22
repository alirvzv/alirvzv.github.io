% دموی فاز ۱ تراز: تابع کاربر، elseif، ادامهٔ خط
function q = reorder_point(daily_demand, lead_days, safety)
  q = daily_demand * lead_days + safety;
end

function [label, days] = stock_status(units, daily_demand)
  days = floor(units / daily_demand);
  if days >= 30
    label = 3;
  elseif days >= 10
    label = 2;
  else
    label = 1;
  end
end

rop = reorder_point(120, 5, 200);
disp('نقطهٔ سفارش مجدد:');
disp(rop);

[status, cover] = stock_status(1500, 120);
disp('پوشش موجودی (روز):');
disp(cover);
disp('وضعیت (۳=خوب ۲=متوسط ۱=بحرانی):');
disp(status);

total = rop + ...
        cover * 10;
disp('جمع آزمایشی با ادامهٔ خط:');
disp(total);
