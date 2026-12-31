/*
  Carlo, a strong Ulimate Tic-Tac-Toe engine
  Copyright (C) 2026 CoderTheSheriff

  Carlo is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Carlo is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma GCC optimize("O3,unroll-loops,inline,omit-frame-pointer,fast-math")
#pragma GCC target("avx2,bmi,bmi2,popcnt,lzcnt")
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <time.h>
#include <unistd.h>
#include <vector>

using namespace std;

// Network trained with https://github.com/official-quantumox/NN3U
static constexpr const char* NN3U_Z85 = R"NN3U(
peiPB0SSi20dGS[4/=Ofp5#Eq0rskx5c9mw@@r30kMy=:Ko2sYg=Y51wI(FWhE[S#vL.QQvkY@4w?U}}vk6R@gH<<50NhO$m9UTn
l&YGWl&Wjqkl7V-000000000000000000000000000000000000000000000)/9y&{5C6(2lj]c[bJy!iSGfX@R#/}3JP!#}U{*3
0SSSe.VfVo2MK#c2MLtm}tZo<}2qrl3igkfW/uvb2(>ni}2pW32MK#c1owk%82%Zr{wVck0rAf1@@q#$1PO&e*w.iO3igbc7xs:w
1ov/*4fd)U2lj(b?V1C[{X$u@}V3J]2lj&a@qVJ>]8w*)}#rb+2(>zm}#uS{1]]zs-@u2s3igwj4/^au}#t{X{X#Jt%nJl53JHwh
%nJ60}2pA@1POM65=-1lZw!xq}U}@z2lsP1008#$1PPFw*w.JX7xsNr2lk2f1PO&e}#mGk2lj&a&@o$#bld]F1POV91][Y85ch+g
4GDOh@qQ760SSMc@qV/%0rrx9.#x(u2MK#c@R)Mi@R#G?@@jex1on=e5=-^H[C-K&%nJMe0@@x54GMCb0S-b$}2px}8#{oB}#uV}
1POV9!bGHI1][V76AwNx}#sXo{5u9l0SSl3%nJJd{5ti@@qN972MT]8]zX*>0rrc2}U%7^00062@qVJ>1owD3^eKgF1onYc0rrx9
{w-.z[=6<m000i62MLtm@@h@#0%5k#2MK#c1POJ5mf0z&}V1kd1PXA0}U{*30@@]k*Y4JV0SSl36Awvr%nQQG2lk[E2ML2d]8x6$
%nR@}}tQZ21{1Y6}tQ:3=&i$B@@j[S2lk2f}#uu?1onSa=&i$B3&*nc2MLnk}V2)Y@@jex0rrf39rl/O7Y:vh{wUo@2(>8d1PX5(
p5>m]%nS5$4fle5000=m1on@j{wUE13&*te@R({0%nS2%8uprG4/=.j<P2kV6-Xmm[C:m74GDFe2(>8ddffqC{wU%f4fk?@@R)l9
1]]kn]8ECz2ls/7}2px}5Dz?ia]<1>@@ic45c9EC9rt^j{w:%*2($297xBHnecbUG}#nRQ4GDLg@R)Ae1]]zs}tQ:34fcLi[C-Q>
@qN043ihaE3JHkd>(gU-5DIz4{wUl}1{1V54fcRk2($29{Y5hi5DIO9%nJAa1]]Fu}#uM[5=?$i}2px}000/n8uq5-%nJr7.#x@w
gxvBO}2p<82(<@982%)wsoep0}2sp[4fcLi@@iGe0SSMc0%5x35Dz>j{X$r}%nJr782$AL2(>kh{5tv05DIO9{X$Z63JHeb2(>5c
cij8C@qVo^9SVit000-l1PPen{5t3)3JHeb@R#(%0SS/j5DA)M}#l<23&*te5=?!d}U{J}2lj=88ux^pp5$j(%nRV&3JP(1@qNDh
3ig8b0%5x33JHtg?#AJL1]]wr7xt9G3ipba(I?1/4flCd}#lY$3igbc3igwjpYHE}}U{%72(%-1@@i(p1PPwt@R)Df4/=.j}#uP]
0rr919rmbX1onVb}U{{65=?Xa[=6a12MK@b3&*ncf984L@qVS[3&{na@qN041]]hm0rAf14flwb0rA5$@@i=m7YUuL%nJ60[bJB/
2MLIr(I?7?3&*Ol{Y6ZZ[C&E!}2rzQ5DI7}@qN660SSu6]z!Z/1PXJ36-XTx}2pu{1oowv7YU3C]8F:&2(>[A)/9H(4flCd%nRA+
/-g%J]8wZ<5=?t0}#l-#1][/b0@@Sc0rA2%aPI-E@qU:Q4fdsE1][/b}U}xj0rro6>(g}?4fcFg[=eT?>kLI-}2r2F3&{e7{5t6[
1]]kn0SY.f0%5h$9@(/K{X$N21ooOB5DA7p1PO-b2ML5e]8w{{2ls=64GMt8L(HNV{5vwV4GL[@@qV-}0@@J90%52]2ls-5bMFqO
@R)Sk}U}og4fcUl{5tE3aPJhR)/9T{4GDUj0@@r369d+a}2v(84flh6}#l)30rrc2%nSc01PXn@695Nz]-39n1]]zs3JHXq6AwHv
0SS@n]8xB84fcze3&{k9?#AMM}tS8Fdffbx@@il71][Y8}#l-#1onA4eDu1Q0@@Pb{X#uo}U{*3761Hr3&?7z(I*$!4GDFe@R#]$
T]Ft0}tZ9!1{1C#}U{P%1{1M2@R)&q1owx14fcLi}2pQ1}2qxn5c97r3&{qb4fc}t]-a^/3ipba3JHwh5chF8}2q=y5DIq1{X$A$
1POS80@%2n0rA5$a]?-C%nRS?4/^BD@qNc85DAjt695TB<O]+>4fcFg)eEm&6-!dh{X$H02lse>}V3J]0%5r10@@x51own$f8#pU
]zYNa]zYB61][(d6-XZz6AwBt@qNoc5c8$o3ip89<]tqV}#og!2(%-10SS-h0rrDb>(g!^)F^g!)/9B<@R)f7@R)#u6Awsq<P2eT
3&*Ol{wUr%5DI>h3ighe!C]ED{wW$&6-^[a0rrJd1onM8@qV=@(I{[:(&da*1onYc4/!iZ4GDXk^/f*T6AFgk}V3A(5Dz?i69e7j
!bPyD}V0.#4fcFg000f51onM8{X$Q3?tWDP0@@Pb@qM)1{5tZa69e7j]-a<?3&{23@R%524/(Od3&*Ch.2Kxk@@jnA3JP&0}#l^0
1PO]g%nJ/l(I{.X[C:411PXA0]zZ-H3iged3JHRo9ru0p@qN974/=Uh3JHRo2MT(7{w.8>4fcLi000ua00093]zY0{)/9v?3&*Ch
}U}Vr@qO2x5=-pt0@@r31][=a@qOXQ69e7j1POS8:]ztt{Y5hi8upoF0SS=i1onA4}U{<4[=5T<%nJi42lkRw@R[kB@qM%33JQha
5DAmu000l74/=Uh7YTWs)eN1-@qM/#0%5r1000r90%5u2}tQZ2(&d4!)/9s*2lkqn}2qum6Awsq2lsY41POP7@qVV]5Dz!h@@iAc
}#uP]}2pQ13JHhc0rr(n0rro6{X$*9(&l$:}U{P%@qNJj1opaQ0SSA8008@%3&*nc%nKzC5c8+i2(>2b:P8ks@@qx=1PO&e@@r2#
1PXG2}#l-#&q-/R3iged}#mrf]zZ0m4GDLg}tZG{gYWHO0@@x53&{na6-^B%yxjqj}#ntI3JP&0}#lV%1PO&e2ls=60rrc25DAHB
}2pr]6Ax(*2lj@d[C-H?d/YRJ0rr913ip586-^?80rr91]-5d@1{1z$}tQA{2lkbi2ls=60SSi20@@/h{w:W.9@[h06-!mk0rrYi
n=X!?0rrr73JHeb5DId%gxvEP@qTOk000ua}2yl>2lkej4flCd1{1V57YUuL{5tE35caD=1][V71POP7h30TQ1PO]g2MT(74flh6
2(>8d{wZ/=2lsz@@qV=@1][=a2ML2d2MK(9@R)Gg000o89SNI!5DI>h{wUE1vGuxb1PP2j4flzc2(%/3L(I3?{w.2<2MK#c@qM=$
1onP94GD>p0S-l11ootu{X$H05DBS/3&*zg000f5eDC+H2(>wl3JQe90rz->*w.cM{X$<a8up3y}#uV}2lj#e5c8}n}U{P%9SMVI
{wVDt6-Y0H2lj-74GMLepYQs>3&{k93io@55DIj#9ruct}U}=u3ioO}{Y7i(2(>be6AFdj}V3D)0rr-j}U{{6762SX2ls/73&*wf
9SMfu2(>8d4flzc5DIXcN/AS)]-adP@@q&{}tQM$1onP93igng000622lk2f007)Q762oN2lj/90@@G8j]>DV2lk2f3io]40rA8#
q#=}0}#p^s2lj@d{w:%*3iged3JQe90SSi2a]&zV{5tl%4/!iZ3ip583igti0%5r1@qM-%2(>5c5DI?gbME/A%nLK*^eKdE0rrc2
1onP9@R(%12lj&a00062{Y6pN@@iYk1PO/d@@i622lj/9{X$r}3JHeb5c8!j-S2#t]-5!e?tWVV0S-l11on=e@@i621POP7[bAy*
008G/2((1D0rrr7}tRuk1{1S4}tQ^43&*qd836ZpVJ6$8@qNMk/z=6Q008#$1PP5k0@@Ye0@@Pb(&dd?@R#-]]-2:d0SSr5695Bv
2(<@9@@kp+2MK@b82%*u.#xYp}V2dD>L>IZ0@@r30SS(l1][&c4GDIf<nPn.1onVb}U}(x1PO=c%nJ/lblmSv@R)xd2MK]a4GDUj
6-Xyq}#ntI/8DfV00000008#$1on/f4fcwd2lj(b{Y6<+{X#3f}tQ*56-XNv2(%@7@qS#23JQ561][S6+L}Rz@qQmb(I?j(@R((#
2ls=6000Vj1owx1(I?7?0@@D7{5uDv]zX*>8#{cx1onD50S-o23iged8VY)qXC#Hb@qP4.:O#.I%nS5$1PXD14fc>r1onM8{w+6<
%nR3S]8xQd}tQW17YUrK2(<@9@R(&$4fcze6Awmo?2ErL}U$Qp!=b%R@@il71oobo1]]2h2lj/9(hQ.Z@@q@%3&?yI@R)c66Awvr
1owx10SU:>3igbcbME/A[=5N?@@q-)*w.DV0rA5$0@@-f2MLwn1onG6>(g.+@R)64@R)Mi0rAf14/^KG0%5h$@@ic42(>hg@qN66
r@&0{%nL)}008]@@@iAc1]]Ct]-23]4GDRi3igkf}#mxh}U@kHYz&0l)eE7^1][=a{wUr%2MK]a0SSr5?t^lH]-23]0S.-&@R({0
1ookr}tQW15=-7n8VP{t}#uf=2ML>BRVcX$)/a761POM6{Y7c<4fcFg}2q0ceDC?J{Y5eh}#l{4%nJf31PP[I}2qJr5=-1l@R)f7
{wUT6(&epiTn-k31on&g5=?}h3ighe2lj&a0SSD9{Y7o[}2v-3%nS5$@@ii61]]}H}2pJ#b(^#D4/=Uh0@%hs}2pZ4.#GSl}2qrl
b()#B0rri43JHne4GEsCui6V#]-3PB0092#@@il71PPUB@R)955chXe[=60$)/brF{X#0eMhZ{^0rrMe0%5u20@@/h2ML2d3JHCj
mGz#U}tSeH5=-ao@R)c62MLCp0S-e#4GDLg5Dz$m}tQA{@qN/rQYpt[5DAjt3igCl000i64GDOh(hIa>]8FW*@qNYo{w:{/{5tc{
3JHkd@@ot83JHhc}tQP#@@j>R]-30kMh**.{wUK32lj-72lj=83JHkd@@ir9LMgW-}V36+%nJ91@qNrd0@%UF0@%XG1][=aa]}Mv
1ow5[2ML?A.V6Vq1]]kn3&{qb1PO(f3&*Lk)/9Q]cJKbB}2yo(}#m99}#l^02lkto000c43&*qd6-Xvp{Y6HT)F!47Ob-u+000Vj
695Bv}V3D)1][Y82(>tk1][S61ot?f@@q@%}#lS@1onJ7@@qG/5Dz?i0rz(]}#uu?7xtGR4/(Uf1onM81]]bk{5t3)4GDLg3JHIl
Ne^f=]-5O81owu0@qM)11][(d@qNoc3JHne{Y7o[1POS8blfv%1PXG2%nK5s5c91p}tY%:2(>2b7xs%C=hN+z}#nXS1{1V5}tZu(
1PO&e0012t4fcOj}V3M{{w:*=696AX0S-5@9rlVK4GDRi000310SSi27YUrK.t:Jo}#uu?1owG4@R#]$1POJ5%nR#@9@(ux(&m1+
1owA28VQ(U3JQ56000#sc&:OO1owG42(>5c5=-jr[bAB?@R]:}2MLkj}V3J]0rrl52lj=85Dz}l1POJ5}tQW17YUDO%nJ919rlSJ
3igwj%nJl52MT]83&*RmPz[(>@R)&q7YT{z@R#={1POS80S-b$4flCd0rA2%0ryZJ5=:0N}V3x>c&:FL3JH>v1PXD12lj/98VQ3w
:n=es0SZaq}tZo<}#uV}1{1Y61ooXE2lj@d[bJaY@R({08#{@U2MT=46-XHt5=-jr%nJc23JHhc2lk5gk(.e<%nLy=008-)]zY6@
2lkqn}#rX@3&{tc[=eK!1owx19rmq:}#uJ)2(>hg4GDUj@R#/}3JHhc5c9as&qS]W008cX1owD3}2yr)2(%-11][Y83JQha@R#]$
000f58up-S0rz/)6Ax6L0S-b$}#uG(0%58}@R)MiaPRMx%nP+i1{1z$@qN@v0@@A6{X$o{3JHqf9SMlw]z!W!]-2)h4/=}p)eN7+
5=-ms{5BW:1{1M25c8$o2(%Y0]-a:/1owD3}U}ui0@@/h1{1S42(>2b6Awpp{wVim4/^*O1PO=c{5t^c4GDFe{wUc[2lsY4}2p^6
=J0[z@R@R(2lsP1}U}Jn1]]Ct@@h@#1]]5i2ML8f[C:Kf}#n2z4/=!l2(>8d3&{tc0rsUJ%nS5$4GEsC3&{85}#n$.0SSi2}U}ie
1on/f2lj(b7YTTr6Awys}2pN0%nKwB2(>ef{5t*deDt?L%nR#@0%5b@1PPnqgYWEN{X$^82lk8h}#m-r0rrDb0rrx95c91p]-2B4
)eEp<0@%IB3&*.p3JHCj1POP7%nLK*2lsV36-X^BpYQB[}tWI}bld(E@R)]s1PO/d2(>kh3JHkdblm-y@qM%3]zYQb0SSi282$3A
3&*Ol000001PXA0{X$A$cJKhD@@q=[@R#/}}tRPr0@@D70@@G83&*Ol2(<#a}U@XU]zY^g0rrJd1][-95=.[i0rrc23io#63igCl
xAebm}2pZ400031}tRMq1PPbm3JHCj3&*wf7Y:Km%nRM/6-YMX1][&c1][@f4GMLe%nPw72lsF$%nJx97xsKq0SX!(1onSa[C-:]
2(>zm2MK&82(<#a5=-yw[bAZ{}tRVt1POJ52MLOt5=?$i)F^B(1onVb]8F:&&S5@T@@n.)]-aZ^0SSD9@R#P>l&WR}}#uS{)/id-
2MLbg(&ltK}V3P}!bOUi}tQP#]z!T^0SSMc1onD5hurZQ0SSMc(hQzQ%nRY<}#uu?bld/C{5B*!}#uS{%nK!N4fke.}#uY@*w*)D
{5BW:}2pr]000o8]-2i$Sq=>#007my(I?4*0%5b@@R#S(blewS@qM-%@@r2#0@%>L{w:BT{w+0?%nRD=}#lY${X$x%{X$A$69e1h
&@n#U0S.-&]8F4Q@R#M<%nS8#g64sNaPRur2ls-50rrYi@R#3W@qV-}+k.em}#m37{w:{/@@io8)eEd/(I?7?%nJ(n{5B:=@@io8
}V3M{j]>JX@qV=@00031@@il7)/gMi)F^j/7xBjf00000{X$N2@@if50rAc0{5t0(@@pBDbMNYv@@i620rA2%cJK8A008(}}#lV%
%nRA+{5BsS}V3P}3&]#2@qM=${X$K1000c4{5t:b=&i$B@qNYo]-aK.0rz@}@qVD&kMzt}{5B)*@@h@#}tZ0+{5BdNhui*V0%4Y/
1owk%{5ti@1PO=c0SS=i?2vxP@@i&o]8FE:0SSu6@@q=[h#<G&]8FN^}U{J}0STty}2xdH000r94GMb2}2pr]{5tB20@@-f]8xE9
(hH}/007sA]8wZ<0S-2}}#uG(fAqdO}V3f![=eH^1{0iN[=dOF]-a^/5DIRa0@@A60%5b@0rrf3{w:*=irf9X3JIWS{5C0<%nS8#
%nR&[3igwj@qV=@3io@50SSu6[bIIH1PXA02MTC})eEp<1onSa1POP7@R#={i@/A:3in3A)F)g=@@qu+%nRu-@R#/}[C&K*}U{V#
2MS/.2lrSX]-a)&l&=(V(hQzQ2MTO#%nS2%}2px}5=-1l2MT=4]zYv40rz@}008S<[=6Hc000f53JQha}#n.T[=d$Q0rz&[}V3A(
)F)j^3igti{wU9)0rz@}>L>U+2MT2!]-29}}#uA<0S-e#0@@u48VP{t0rrf3}U}lf[C?ny{Y7i(*5HZA]8x0@2MTt[@qM=$>kUCX
G-zqS1]#%G@qNc8%nR]{}#uS{}tQA{@@i31{w+c(}U}cc}V2:U@R(&$3&{na[bJB/4fc+o@R((#@qVM(gYNTU3il[4blmYx@R#P>
0rz]{{X$x%}#uM[1owG4}2yx]}2xsM@qVM(2MTF@}#l<21PXP50rz@}%nJo6kMy#*3&<lb[=eN/0rzY<@@qD!@R)(r}U{J}0@@u4
%nJo6{5BgOiSGcW1{0&^{w+c(3&{h80S-i0[C-)%aohMB3ihmI{Y7f>0rA5$}V3A(}#mSo{w+c(1owG4@qNia@qV6Z]zY3}[bJm:
@qV=@3JHXq0@@Ma)eEH{oAkz11{0PY}tQZ20S.P!008u+@qNlb]-a:!7Y:Km1PXA0[=dID%nR/)69dU72MTI%1PO&e1onA4]8F:&
1][/b%nJ(n{wU:91][#g@R#V)4fcLi}tRig}V3A(0@@Sc@R$*Q)/ia.[bAy*]z!W!1POV91owk%}#uG(2lj/91ooCx[=6Ba0S-l1
}tZ3=[bBa5]zYs31{1S4{Y67H4/>O*&@w(P}tZu(0%4P=3ig+u0SSl3)/9p/[C-^{0rt{@}U}Vr0@@D7@@i93}2px}@@iMg(hQ.Z
2(>ni}#ul!}#uu?)/is!}#uD>4fday}tZA[1PXq%Y-n3i000&o}tQ^4000i60rAf1{X${caoi8Q)F)7-0rrDb]-9Fw>kUeP]z!Z/
@@q@%5ch.f00000<O]qZ1onM80@@Ye{5ucm1on]i}V3M{{5tN6{wU*b?t^GO}tR#C1{03I>(pRY}2p^6@R#V)4fc[s008&{1{1P3
?#A-R0@%ODfAqBW%nS8#@qVG<)/9m!{X$<a}tZx)%nJVh@@q6V?V9rH)eE7^{Y7c<4/=Rg0%5b@{wUK3.V6Sp0SU7T[C:Ti1onYc
}V2<X}U@wL]zYE7>L$OZ%nJl5}V2:UdfftD}tZc/]-aK.5c97r1PXA0@qNuemf9t!0rt4U@qNGi1][V700000{Y0zS{wU:9]-a%>
0SS@n3JPn/&qS=S)/9B<)/h!R5DAKC2lj]c[=63#B]RWC%nK}R0@%8p1POP7%nRP*{wU*b]8xB84/(Od@R)64)/hzG(I{qL}#lV%
{X$i[}tQ:3%nS8#[bJv^l&^n!1ov#((&lOR%nS8#}V3i/2(%&4blmDq3&{b6@R#u^@qV0X%nSc0@@q@%]z!*&000ua}#uM[{5BQ.
o8]7{1]][G[C&v+@qVf:008J*0@@Sc836Qm@qV-}]8FvZ4/>t-(&c}+[C&v+0S./>%nJ-j@qVM()/i1Xbld(E1]}i{)F^W%0rz]{
009600SS/jdffzF3JQ87}2xaG}#ul!}tZf*@R#D*{Y7f>1PV%I)/is!{5BsS3&*nc3&[rE]-a**{Y6)=1owu06-XHtgxvvM]8w{{
%nRM/(I]oi%nR@}dffhz[bAv/0rrGc{5t0(&q-/Rr@-p40S.][]z!*&%nR#@}tQM$0SSl3fAz4J1{1w%)/hwF@qUHJ]8w*)2MT/5
}tQJ%1]{mQ}tZx)]8FH+000001PS-D7Y:Nn@qVY{@qVG<008]@8VY^n0S-b$}2qcg}#tEK[=eT?)/i1X}tQA{1PO&e}V3r&{Y7l)
bld@G2llaK>(pFU008-)@qVi+2MLLs8uxTl@qVV]}tYgG}#tQOgxmER2(%z[[=5N?1oobo}tZD]{5t6[h30WR1]{</[=5N?008/]
@R#Y[0@@#m9rt%o{Y7l)]-2y31PWGX{X$u@@R#V)@R#Y[1PQ{<%nJ91[C-Q>ec2+L0@$gU)/9v?@@qr:008-)@@h@#c&<2w4GMn6
]-9en[=d+K}#uG(1own$/-8lT}V3u<@@ii6[C?$SG8+-F002)@0S.#{0SSr5%nJo64/(w7}2pQ1]8F:&@@q#$1ouHx(I*?:[bJv^
^F<EL}V3r&@@if5]z!N+nc5U?005n-{5B</008#$@R#(%{wUi{{wUu$2(>be}#t7z6ADLX]-1)>1POJ5-@uew00031@R)f7)F(>V
L(y)!0rw}}>L>$>0SSu6%nJr7}#mca0rrSg}U{J}@@qM?0%3{L(I{+Y}2yx]/8Du.0rrDb]-2f%@@qJ*]-23]1]%8K@@q(}@@h@#
0rri43io@5ciaFP%nJc2@@iMg1{0Y-{wU9)%nJ60+kS7O0rrx9@R)c6[=eH^Z5F9k@@lm6@R(%12(>tk}U}08%nJu80SSVf@R((#
1on&g6ADFV)eEm&}tQZ2>L>[&0rr91@@io8]-aQ:Y8RTb0rri49rt%o%nJl5000Ge0%5k#%nJGc4flzc2MLwn2MS@={5t3){wUo@
=I[aH0SSl3@@i62{5C6(<nPbW0%0VE}2x<-0SSr5@@q#$1PO]g{5tl%0rri42lrxQ1ou*Gbld&D0%5k#&R%q^0SSA80SSMc[=5^[
/z+<K0%1tX}#ux&0@@Ma}#l*10@@(j{X$H01{1Y6@R#i-5ch1})/9Q])/9E>:O#LD1]]kn0SSYg(hI7<9@(rw0rvAB0SSr50%5r1
0rAf1}U{P%}U{:12lj(b1{1S4@@pNH(hQUX4fcLi2(>2b{5to$0S-o2{5B*!6951j0@@(j8VP{t@@i31008u+5DIUb@R#V)4GMt8
}U}lf1{0DU2lsM0>kT@J@R(%1%nJ910092#008@%2MK(90%4AZ4/=>n}#u9:}#uJ)00000]z!:*[C-H?}tRff4fkw!2lsP1(hQRW
{w+0?%nJc2%nR@}]-a)&huj0.2((pL3JHOn0rz#@@qVP)]zYc$@qM/#1PXA01oo8n@qU)U2MTI%<]s]K}2pu{1oo}L[=eK!1PXh{
1{1Y60@%+I2lk5g}V3A(}#uP]4GMq7blmVw(I{[:0rrGc}#tpF1owx1]8FN^}#l<20S-i0}V3M{)/im=e=V7Q1oqv28VQ9y@qM/#
}#ul!008Y(1PXJ33&{e7{X#ll}tY4C@@q]@[=es.}V3P}2lrAR@qVS[{w:^+3JHne1ov6Nm/-kZ{5B^^1PXb[}tQD}{Y79&{wUE1
1oo8n}#taA1PXb[>L$hO1onM81on@j0rz@}@R)02<]kwZ0ruNeaPJkS@R#P>008G/3igFm}V3J]0@@A6]zY<i0S.-&gYWHO]z!dR
]8FQ!0SS(l0rA2%}tQW1m/SL&0SVj25=-jr00960@R#/}1]]el]-a^/[bAv/@qNGi5cgR/2lj]c&q-GI5=-1l1PQEY1][=a}tQZ2
a]?=D0SS&k5c8>l%nRY<@R#Y[{w:{/}tZi?1owA2%nJ]o0rzA+%nR=(@@qS<0S-l1[C-E*008#$>(h1<1][=a0@#s3}2x):1][-9
@R#cZ1{1V5@qNoc%nJ60]8xy7007gwDi10B[C&aW@R)rb{5t3)1owx1}2pJ#8uo%w@R%!n)eM}Z0rz->@qVl=001qB}U{<4}U{:1
]8FK=1{0JWvf3uc0%52]]-aT+{X$x%@R#Y[[=6j41PXP5002y!{X$Z61owA2{5B*!}tRPr0rrYi{wUl}]-2y3}#t<VI2^IO@qV-}
0SSr50rrDb}2y6/2lsP18uo:q1on=e{5BW:008]@{w:{/1PXD1a]&2K3JHtg]-a**}#t:SpYHQ#00062@qM%3@@i00}#uV})/9}2
aPIVC0SVB7}tZD]0@@D7}2x%=1POYa%nJAa0rru8>(i1g}#s>tLk>W+@@h@#1onP9@qNoc008#${5tf}]z!<<0SS&ka]}Pw008#$
00960}tQ{81on=e}U{Z0[bBTk%nRfWv/VAa]-aW=@qM%30SS&k0S-e#[bA<$XbMNh1orxv[=5T<%nR]{@R#3W4/(Re}#l)3)/9N[
0SSl3}V33:-Sc2t}V3i/3JQb8@qM/#1own$0rr(n]8wZ<0SVv6{Y79&1onA4{Y79&@qO5y]8xg10rri4]zX*>6-^a<wb(]o]zY3}
]-a)&0@%nu2MK(9]8xg18uo<t@@lQh{5tl%1{1h[}#t)W@@iGe]zYp24GD.l}tRoi]-9$KASC$o0rA5$}#uf=}U}391POJ5{X$i[
4GMFc0ryNF]z!<<1][-9%nRS?2(>Ip{Y7c<2lsS21PXb[}tX[y}#uV}>L%&E}2yu[}2yo(0rAf1]8wZ<O=nV&1ooUD]8FN^008P&
@R#i-@@iYk[bJy!}2pA@@R#&@0SZ)M]zX^<@qVY{]-asU0rri40%5u2{X$o{Y8I*i@@j>R]8x6$1PXn@%nJ91{5vbO{X$x%4GDOh
}#uD>]z^XE]-a:!)/hRM]-a)&000l7{Y7f>@R#&@T]ww30ruKd}tZD]@@qS<008(}0@@Ma9@#ot@qM<0@@ixb}V27B}V3P}]8FvZ
>(pFU0SSSe%nS8#)/i4Y*Y4rP001ex}tZA[1onD5}tZu(@@il7}V3G[[C&E!%nKqz{Y5}D]8w<[}tZ6^[C&7V0@%8p008#${w+9>
.2Bxm0STnw9@#ot%nR&[008/]}U{<4}tZr>}2px}@@qu+}2xgI]z!Z/]z!^?%nR(]000Ph1PXt$3JHtgH5.eL0ruEb)/i4Y1owq#
@R#P>2llHV]8FW*1POM6@@jhy]-a7NdGxFH[C&7V008V>1PPwt1owD3}2pW3aPIGx0S-i0{Y7l)@@q=[@@q(}008cX)eNa=}2pQ1
1owq#%nQ:K@qM<0>(pnO[C&s:0rr@p2lj(b@@iAc6-Xpn1PQ:!}#lV%1PX2>@R#V){X$<a[C&gY5DI!f0S.(){w:dL{5B</0rz=(
1][]e}#l<22(>.v}2pJ#&@n#U@R]Z]{wU:91{1t@}tZA[}U{P%]z!K:)eM$.1PPbm{5AUz{w+6<>kT/F]zY6@}U}og2(>Lq0@@G8
quc!0@qR-Q}2p<80S.G+@qVu/[=5%%)F)a:{X$i[@@q-)1PW6L]8FZ?1owk%&R@(T0rr/l2MLRu{w+c(>L>!/000Ph}2qok2(%k&
}#l-#)F^!0]-1%){wU9)@R)rb@R${T@R#M<(&lXU[=5:)0@#0{@qNMk0@@x5^eKjG004@S{X$%d0S.Y?008]@{X$l]902%q@R#]$
@R#9Y{Y5!z[C&B^@@q]@>L>}<1]]hm1oobo[bAv/gxmER}#rI)@@i-l2lst{}2pN0)eE4=}V3J][C-E*}tSeH1ouKy[bJy!)eE4=
}tQG@1opZ/1PPqr3JHebf8#1M1ooUDeDuaT0S-5@@qN97}2yo(}V3u<@@i311POV9}tYNR{Y79&[C&p-]-23]1onYc2(>Xu}2pJ#
iSGu:@R[by{X#ik1PW#<}V3r&2lkto[C&v+(I?4*@@i62)F(zIh30TQ]-agQ@@i930@@J92lkzq@@il7dGxRL0%4/&%nJSg1own$
}tZu({wUZ8(&l?Y0rA8#@@r2#5=*FZ{5ti@[C&s:000933JP+$4fd1v{X$u@e=V7Q004cw}U}390%4J:%nJ60]zYE7]-aW=<]kC-
4GM1#[bIzE}2yf&}U{J}0@@D7@@qiZ0%5x3@@io8ec2[P761Zx008&{{wUN4[=5^[}2w$C1PXJ3%nJYicJBzL2lj(b0rAf1QYyL$
%nJo6@R#6X0%5u2@@h@#5c8?k3JPz<0SSl32MK(9(I{?.005[@0rA8#0rru8aoibR9rlix1][Y8xAewt}tZA[@R$dx0S-i00rrr7
aohPC5DIXc0SSr5}#l)3)F^[30ruWg0rA2%000Ph9rtQe2MK(94fcFg4GD.l{Y7c<0ruEa1owD3000005=-1l3&]]00rA8#2(<@9
)F^Q}0ry:K008#$0SSPdbleOY0rrf31onP9uJpGm{5tf}@R$EG@@q#$0SSSe{5to$9@)${0@@u4]zY6@&qTb:%nQyA008]@000-l
4GD.l9rlcv2MK&83igIn}U{^20rty+0S-l1000316-XEs3ip890rru82lk5g(&l$:%nQWI1{1V51PO]g7Y-[42MK(900000)eE7^
}tQ<6@qUvF0S-l1%nJDb1][&c7xtMT0rAc0@R)c6)F(}X003ya1][V7@@iMgbMNMr1POS8[C&K*@R)f7@R#&@%nQQG1onA4@@il7
eDu1Q4GEdx1owD32lk5g)eEK}@@lWi0092#0rrx99@(Az761Eq3JHeb}U{M@}2pA@@@jCE0S-o2000o80SSl3761sm0rrr7@R#(%
[bAT[%nQjv1PXG20rrSgdf7y?3&*te0rrc21oo8n3iged@R$HH1][Y8%nJ602MK#c%nJi4@R#6XgxvEP4/(Uf%nRA+3&*Fi@R#]$
/-g:D@@q(}0rysy]-s{?1][=a@R#u^2MK(9@qVV]}tZD]}tYsK008V>gYWEN0%55{1PVQy000i60S-5@>kMa}6-!mk@R$QKCMv^z
0rAc0@@pgw2lj(b0rz@}@qV/%@R$*Q0%4-*h#%0U2ML2d1PUR6@@i62008]@/z><I@@q&{4GK-MeDC!I008(}004oz1onJ7008=[
8uxWm}#ul!0S.=<hurWP1][Y80%4oV4GDOh0S-8%<]lg#}V3J]2(@YVCk}WA@qM{2%nQyA1][/b@R#(%=&i$B@R$:O1PW=^lid5=
2(>8d0083U3&*Ch0rA5$.t<Mn6-!7f1PVdl6AFdj0SSu6002Z)1POV9008&{{wUf]@R)rb2MTL$hui*V1owk%%nR3S4fcLi0S-i0
&S5JH1owD3@@pTJ0%5u20rrr7@R$aw1][/b%nJr7}V3P}@@q0T@R#i-irf3V3JQkb0SXtZ3JHqf008&{/-gBu0rz@}@qT!pdGGFF
0%5o0%nQyA2MK@b@R(%18uo%w@R#G?0rzS?huiZS1POS8@@nn-000930S-8%(hQzQ76ask3JO(W3JP#4%nJl5003402MK#c%nJl5
(&l$:000r90%4Y/i@]fT4GDOh007my1PO-b0%5e%!C/<Q1{1J11PVZB3JHkdqudgbY-f.!8VXy/7YTNpXC#s64/!@%3&&x&}#tpF
2lj#erSBPH]-39n}tZr>%nK+M]-amSYz&Dywb#A9aopo#>L)1i1]]>F1][/bwDh@nf-X&=}#nzK@R$pD4fi1382$@.1]]Fu0rrDb
0ry*M8V/<o0rrl59ST1Qh#}Oh>kMF54fd7x1onYc<nYeV4fi:m]z=Sa}#lS@2MR4c4GE4u6AE4<(I{OT}tY).!C]1qRVdeb[=ey:
f-Ztp3JI)Y[C+oA@qNGi4/(k3kMzP2!bJqC}V1Fm2lrlM}U}Ppo-M)F7Y:me^eKHO[bJm:VJ6$87Y..Ug635d82#w>9rsT&1PW@&
fAAu$^F@qd<]n((0rzD=]-9?G@qNAg1]#Qw[C-N<pxn0a:PqqsZ5F&F>L%lndfef6@R[CH4fdBH)eF49@@qfYfAvpom/X?O}#tTP
2MS&+}U}Jn]zY^g0S.#{<nX&M[bA^@7YUfG[bH-nnc3:h82#2:3ihdFdGAJJTPez5900$T82#&2@@q]@0rszD}U{:1]8DYe0S.P!
@@i93}tZ0+z2<!u3io/1fAw//1]{BV3&?sG3&*+rDh){AcJIo*0rr&m@R$:O1{0AT0rr#q}2qcg0%5k#}#sha}2Qr>&@oI?<]tbS
mf0z&6-YV.6AEF09SR2%jPCDZ4fddz)F<Y@0SZZI%nJSg@@jex{5tH4)eM?W3JHnf&@w=M?2w8?}V0O}0STkv@qN]u2([/y001ex
wb#Se<nWKb1]]!D0STUH3igedCl6q@8uxvd}2w?y5DFNbo-T>^[=6ZiFb]fu9@)qYe=WE60S.@]@qOIL5DAjt5Dz>j@qNrd2lsh(
1PXb[@qOtG69dg{!C/HG}tW#8Q5U2&bMF!:d/.j5000Ph7YUcF2lse><nQ80G-z}&?V6}Z8urRn1PWoR2()9*2lk5g9SU6#aopo#
1PXt$f-.1G4/^1r69dU782%{x}#m=s}#l-#/-aFx?t)cD4GIg.6AxfO3&{e70@$Z?/-8=*JSxaV835[2<nXuyiSOsx4GE:Ob(/!5
f97em001hy2([/y{wUN4rSDq6-@x#T5DApv1ovDY}2y6/<O{F9ciaXW3imNns]YioB]J6O1oo>J}#t*U001FG}#nbC1PXP5^F(c9
D&S463ioF[mf6Z}5DAHB0%4S^@R[UNfAz1I0%4J:&@w/Pf-Zwocibd*%nS5$<]l!g4GEQK4fl83[C!)Q0@@Sc?t.J}}#n2z4fk#0
2lsI#*w-q@dGCUk>L%9j6-:i[o91IZG8=+?3io@53igwj1PPRA1PXt$)/goa4/V>o4GHRJ1]]no1PO]g%nKUJ>(iaj5DIF6]8FB-
[bCiAPA1V=3JIHN69d.9{5B:=1][#g2((*-]z=SaLk^0i?2EoK5=*+*1PP2j%nR3S1PPXC5chn2{w:BT0@%tvgYWyL3JIdDc&=Wo
Di9)x/-8iS9SV9rcJCa^ZwX-B-S6lz}2q-x1PPUB}tZ3={Y7l)5DAvxuJo3+!bJ.Oa]{r@?#r(XKn#xZUk!X9(hIj[69e7j}#mYq
+kSvW>kTus2lkIt3io(3{Y6vPkl7Y:4/^gw1ovM-X=iiv-q[]$:n=8q2(>qj}2x):^eSea695:E82%%y:O#.IZw)G#0SYC83JHne
{5tv0M&tIm8uq&1Mh/Or/-8xY7xzqK7xt0D[C?ev4/(4$]8E.H3igFm-Sb@q%nJ-j&S4j64flta5=?z2{wUK3dGx}U82$JOm/SL&
LMfqo3JO#Z&@wMG4/!r:klgMW}U}Sqc&:INc&:tHf-T3gLMeM19SMSH902Nf&S4Kf^/g0YeDw]ONG7$uec7b0To4qW<O{e0)F^>2
)F^d^@qTqb6-XWy.V8K{D&Ct>&q-iB830ba4/!-){5A8j]zY3}bMF..qul7-TPbH7oAruq4fcCf0S.][I#UBf<nXVH7YU]-*w^Ds
cJCZ#W/o!pc&+m/6Ayq%)/hwF6-XZz0rtaX(&lqJ?2wS1huqOkLk>%<]-2<g7xz}:]zX^<9SMJE5cau-o93yu=hPD@[=6Qf3JI{Z
]8x9#69dX83&*Lk]-a**W/s8wwDh@nhVKG>&@v^kLk(3(1PXM47xxo()F?88bMPj(Y-m:9)F?tf3JQkb]8FsY)/im=6AwQyKo1+H
+kZ/dd/!Sf]-2Wb3&&o/iSHf25cbo5)eFvibME@E1PXn@bMFnN4fdjB(&dK%tl2oo5=!l%@@i(p82$fE3igIn>(pOX7YVL@)FWa^
oAkz17xy6d)/9>0aPISBo91$>c&+:$3&?pF)/a45uJpJn2(]qK000=m4/^dvaop)g4GDXkblfO3r@.mXnb%?l5=^aR]zYv49@#uv
836vfblgyq4fdNL(I?y}qVE142(%q>0@$dT9SMSH8VQxG[C&K*2(({+nDwU/h#>017xu=3(I?E%9SMryh#@TKdf7v*2ML+y}2qii
t(UDp2MMWZ5DAZH82$iF7xByk)eE4=5DBM^Ck}gl.V7IObll9<)F!Tob()Jo008=[82$9C2lkLu.#yqGpYIde695Bu@R[XO9SNC=
4fjfya]?Py4GF9YzufUnl&X267657G)/9$3bldYzecbCAb(/1!}U@8D}2pN0uh$Mq4//923&?jD3JHRo8VXW[)eNa=aojt2nb@?]
jPDb}765aJ]8xv6aPI=Firn{QaPI@K3ig!v}2p<8nDoOc2MS#^0@%}N9rlSJaoikU}tZG{g5@{bx8}#imf1qc69aB3[=6j4blekO
:]zeoaoikU2lkRw}tQM$ui7394fkn+1oowv6-XNv9ru3q3&*te4GFu^rri3#h#<($832f^[C+3tdf6.Q%nRS?9rl6t2((pL[bBQj
pxg[92(<@a1oozw7YT^v3ip27(I{[:763q]zVGtc?#jz(4/>>]3ihpJ9SNO*cJI<1a]>sq3JO=TE/Hz/FC{hZ1{1J15DBuZcJDyi
}2xTVec3aVhVPDH3ipkeg5$nN8uq#4)/b(Vso8k0vf0h8p5[#dgxnr[5cc!LkMAFrn=W@L*w-Y75=+8}]z!vXIVt%wec59squfC(
dGE3Vi@&vZVhVAR4/>$@+(sTw1owJ6763P1?#r@ZG-EFteDyw4UkYdn1PW#<gxqp(/z=fT008&{.VnD>@qN35e=X(KY8JVG5cht4
zuet?Ne?%w8urCh&@va1w=R8}4//Jd^F<TQ761Quf-S<b<nXYI7YTZtg62#b5c9:K9rm[@&qS]W1{1J17Y-!1p5}*8cJCN}]-9UB
l&Wh!4GFM<>kLzY6-XKuc&=jb5cg?(cJBnH4GD?o@qOFK3ig5a2(%w)[C&H/cJBnH5=+x3eDt>M1owk%gYN)-4GEjz%nRP*5chk1
3JI4Ao91kRh#<x/}2rRW=hZGq{Y5tmh2#88>(hR5i@*5%-@B9Ve=+Cw5=-KA8#{]T4fk!}835H)}#sLk*5A8[Hx4IUiSG]}<nTx8
wDvw.[C^.jrSGu6@R[CHx-GaMD&BfFbMMQ09rn.j003Ti@@n>}kle+7TPc9oMJc:YLk(<do-L$f*5GF2ui94^9SQx-Bo4E6rSF]{
ZYkOV@@9#sh#]6u69b/E+M3D08usKLy5?-zR#IeAJq]QLbMLdIdf0iC/8FnvQ5S:AZYiJ$4fff7eDv<j%nJ-jf8#*?XbTbvqulB<
/-g:Dn=U<<(I&Wv{wWzU!bH9Z]8yftqVMK>>L%rpB]R%K{w:W.@@qJ*OD5A++L}XBZ5M*^9rrRHOC#1T3JN:q6-X)E@R)Sk*w-5>
4/^dvblmxo%nK.L1]]tq(I?!63ihgGUM8Vy(&f&.F=FdqRVpSo8VQ&T@R((#gYW7C>kUkR}V1RobleRZXb.@%dGzZl4fdayDh]S0
=I[KT5DCSc.VeG)@@k)%u&Wqdw=MGAcJC7={5t6[h30HM>L)Ev2lrJU@R[qDDh%JoIVtd9b(!5FqVE^q%nJGc001+O<nX@P{5u]I
j]>iOe=:x2f-S3<{wUQ5bld(E{5uPz1][-9{5ty1irn:Ll&X57769>7irfM&x-O5g[bAQ)1on=e]zX<(%nK>P]8CrYgYOx[}U}6a
4/(Ib1PPho0@%LC0rzP*4fdjB%nJGc1PWJYblmMt9rtv7*w*Bqdf7v*{5AUzR2K^4+(r4&k(-Os4GENJ}tZo<69d[e4feM(kle}c
[C=h.^/n22{5A$I2(%w))eE>4+M45huJr1+&@tevP-fYDVhT>9klgrP8VSk9[bDh:a]}xq]8A1@E/M.M^/k<rS@Gj3*w*1e)/9Z@
}2qljXbNfyN/EEeKn%a%0%1!<.#F)0}2r5Gj]*@I?V6eEV&yKnT]Lv1l&:W}XC@-j5c2SeR#LVOE/C=nlic9D*w?fL*w*{E@@qM?
x8&?IjojExaonIy{5to$>L(}g1{0SZ9rtB9(&i7D4/&)m6-Xmm8VWRL[C&4UTP6KCirnHE?V8*t-q/Ad.VfAh^eKjGirkYK3JJ*1
<nYeV0@%IBirnQH5cfrw/-gEvX=iry0@$:&-SbVi2(>zm(I*}^3&].}1onA4.2B/y8#}F?0%5u2@qU:Q2MLkj9@)2Q@qN04}#lY$
]-3@L}U{:1>(pLWdGzTj0S.A-{5tv01][-9@@q#$aPIGx3ig?w@R)33@@kdZ4GGua%nJSg1POS81on=e0S.rYe=U$N@qVo^%nR0R
0SU1R]-2B42($290rrc2[bA:}8uo%w1{0#?@R)Mi4fjPK}tQ<60S-o2}#l^0{wV/D{5t9]&q-AG0@@#m@R]1X1ooep@qM{2@R)64
*YdiK6AwWA)eE>4%nLv+2MSAP@qM%38VQ3w4fc[s@R)&q]zX^<(hQqN@R#0V<nX&M1]]>F2(%z[0rzcVs]YGw764hi1onP9}V3M{
3ioO}@@iSi3&]?$}#uY@]-29}f-RW-?V0PR)/9y&0rzlY}#mca1onG6}tQ*5>(pUZ69ds$768UW%nRP*2([ff}#m68@R({01on-d
@R#o+@qM%31PXh{]8zt.0S.6R1PPbm1POM61]]2hH5.X-aohAx0@@x5@@ixb3iii?@qM{2%nRJ!0S-5@%nKXK1POV9m/-q-}tRff
0rs[Q0S-o23ig5a@@jhyUkXR84fk>%0rzV&}#u6-2MS-Y@R)02}tZD]1POM6@qS]0jobxZ}V3r&{5vCX}#mxh1]]zs2lj-71ookr
aoh=Hc&:zJ}#u3.@R[UN1ooqt}2q0c@@q-)}2yx]@R$ZN@qM%3]8FK=0SZ*K{X$^81]]8j2(%n<@@qV>836vf/8Fnv4/^7t0rro6
}U}lf0@@#m1PO#i008V>irg922(<#a}2yr)@R]*%]zX%]@R)f72MLeh@@ii6)/h[U)/aKj@@i620@$aS}U$yj@R)f71][-9%nJ60
ciby[1onG61owk%&R%F&}U}-t}2q3d0SSr5@R#/}1PXJ3>kR%>@R$^P@qM%3}tQ*5]zYv44GLO&]-aQ:ciiof[C&H/{Y7l)]-2p0
}#mid@qNoc2lkhk}#l<2f97!E]-5t1}2p)9%nQdu}U{Z02(>ni1oo2l1owG4aoogR2MK]a[=eE=)F^y><]kqX@R)#u5=?O7}#uu?
/z$:EZ5F/E@R)(r}tQP#000f5{5t<e%nRP*}tYQSyxi#aeDt>M2MT5/2(>qj{wUB0@@iSi2(>hg}U{^2ciiYr)F>rd@@p*O00031
}#uo?@qM%31on-d0rAf19rl@S2MLbg1POJ5}tY<.@@ic40ST2p2lknm@R(&$0@@Vd?#yy&2lk5g0rrAa%nMd2}#moe}#t:S0S-2}
c&&xe}U{P%9SU*i5=-Hz@@lHf@R)Ae2lk2f}#mca[C&m.(hKuQ3ipba0rrx9}#moe@R)uc1onSa1PO/dh30aB0@@x5}2y9*4/<0q
00031}tR3b2MTb?1][=a}2yl>^/nwc2lrJU@R[}V}#mfb2lkOv2lknm[C&H/jPK%J]-1%)3ig8b)F^s&%nJf3{5t6[6-YPY0SSx7
VJ02!Zw(yR@@i000rz]{2MT/5695dn2lsz@}#t)WfAqsU008&{@qN663JP]23JQ562(%/33io@50SS-h1op:*(&d4!@@q(}0SSi2
0@@D7%nJc22lsz@)/h$W3JI:UYz}Wa2MLnk4GDLg1POYa1ov-!6AE!9%nJl5P-m:!.2IjI1]]Ox0rz]{3ioI]1ov#(1PQdP3JPO]
f90E4}2y9*}#uG()/h[U1][@f@qV/%1owh@}tQ)71]{^^(I{wN1owq#0@@Ye0rz@}%nR#@3JP#42MTt[?2B}+}V39=1PPen2MT(7
1PXh{4/>[{9SNL/0rz0R2lnPvKPi@j0S./>2lsV30%4](0%52]3ihTT2(%n<N/IHH)eEa!}U{<4<P1-H0rA8#@@i934fle5{wUE1
8#}e.&S2?Q@R[kB1PXP5000xb2lj(b3JP@3@R#P>)eE+23&]>#4fcRk}U{)5}V3u<008-)69d.9007QI4GF&@-S8Ie0SSD91owG4
0rA8#@@qV>4GFcZ@qU<Tbljzq2lsI#>(g}?[C&H/1on=e@qV/%3JQ25}#t<VOC$UJ>L%-B0@@u40S-2}%nR]{@@if51owu0}V3l*
0SZBAYz}T9@@iSi@R)952MT-3%nRiX6969O0rzG^>(jS.Y8P8o0@%zy1on&g1PW&/2(%U#008/]@qVo^irkGE]-aW=%nSc0]-aEY
2(>wl2MK(92MMsO1PP8l0%4Y/XbSl6@R(%10rrMe}V3G[5=?$i0SSA80%4&<2MPFR695ss2lj]c^F<jE2MK(94/>$@1onVb2lj#e
.t<id>L}Q.{X$x%@@r2#@R#-]0@@@l@@ic4}2yf&2(@0B/z>*H@@q]@/-8AY2lk8h2(%@71POP70SSl3LMoRvVJ5?Z}#m37%nR=(
@qNPl2(%=21opK:4GMe32lkqn2MT]8}U{S$2(>qj2(>5c}U}ie2lj#e}#m68Fb]ct?tWDP1owG4000i6@R)Pj}tZx)2lj#e@@qJ*
7xt9G3&{tc%nJ60?V0#:9ru3q]-1)>3ig+u0SS@n=hVq[Zw?vp{w+f)4flb4(&d1^}2yu[1oowv%nR6T{5BgOY8J9q0@@=g?#AGK
5=-dp}U}393JHqf0rru8yxjwl?V5&u}tRff@R)f7%nJ910S-b$0rrl5@R#-]4//#p)/9y&@R#]$0rri43igng@R#Y[3iged007)Q
P-scNVhZD@}#lY$@R)f71onJ7}U{{6{wW8L1PXA02({>56-!pl{Y7c<<nPw+2(>2b@@i621onP90S.G+h2)^W>kRdP1onP9@R#]$
0SSYg@R)Ae1onSa@@i935cf3o>kLI-0%5k#@qV/%1PXJ3@qV/%0rsRI0rzx:-Sb92W/m&T0015u%nJGc}#lV%2MT=43igwj008/]
}2wbe4GD?o3&*wf1oohq0S-e#695go@qVA?%nJ60:P7#l<]lt30rA5$000001owk%}U{J}%nJr7@@ic4t(-):0rA8#}V3l*3igti
}2px}}tZ6^@R(&$0rr91quc>2}#mYq1owA20@@Pb%nJ/l@R((#0@@u4@@io8dfeDe0SSi2}V3x>2MT/5000f5@@qG/@qM%300960
ZYjfg?#t?t}tY{-0S-i00S-o20S-8%@@qP&}2pG$r@?%]0@@r32MT(7@@qY(%nJJd%nS8#2(>8d%nJc2(hH.-[=e4S0@@x50@%er
008@%00093]zX{[1POM67YTQq@R({0%nR]{6-Xpn@@r2#0S-b$0S.#{}#l%5c&<nD:]w{K}tQ{80%5u22(>kh%nR&[}#ul!0SS]m
Ne<w?2(%@72lsk)0S.@]0S-o200031000930rro61{1G0{wV0g@qU)U0rr911ooep008#$0SSu60S-i0fAyzr}V3P}@qVP)0@%Cz
0%5k#0SSu6000i6000933&]>#&@p.k0%5x30S-e#0rrVh0SSi2%nR/)0SSo4qudyh%nJ607Y:yi1ov/*@@ixb000l7@qM)1%nJJd
-q/-m{Y0[!0SSl30%5x3@R({0000620@@r30%5h$e=VaR3JHkd1owq#]-2:d%nS2%}#l^0%nR=(%nJYirSAj4&R%5Y0rzM/0SSx7
008&{0SSo4@qN35}#lS@v/NCF1owG4@@q&{0rrf3%nJl5}V30-000o80rz]{tMBG$7xtPU1onSa%nJAa0rru82lsn[00960@R#V)
>(orn2MK(9@qM{2]-1%)000i61][(d008#$0rro6@R#]$2(@DO%nR#@%nR/)1PXe]1owD31owD30@@Ma]8FB-0rr91%nS2%[bAQ)
0rrf31onG60rr910%5k#lJD(X8uxWm000Ac%nS5$@@ii62MK@b000xb2lsw}(hQLU2ls/72lj/9]z!Z/0%4-*@@q/]@@r2#0SSl3
76a7d2MLFq%nJc2@R#u^%nJGc@R#&@2lj(b0rz(]0STOF1PXM40rrc2}U{J}%nR(]{X$o{%nJ600SS]m<nY2Rg63[B0SSl3}#uM[
0%5u2}#l^01PO-b@@qu+^F{3x<O]z:1PO&e008=[0S-o2@R(&$@@i000rrr7?2EfH3iii?@R)l9%nJl50%4P=@R({00rrl50rA8#
]8x6$000311{1V50%4](}#l^00rz]{0rAf1@@q-).Vfxg8VQ9y000l7@@i000rAc0}#lV%0rrGc0rz(]}2pG$0@@u4]8w<[@@q=[
%nR&[%nR&[0@@r30S-8%]8FW*1PV4i008/]%nJf3@@ic4@R)33}#lS@0rrl5<]rc@]-a%>0rrr73ioR@1PXM40rro60SS-h1own$
.t<Jm762YZ%nK2r%nJr7@qV-}0rr910@@u4@R#]$(&ju(2(>2b0SSu67YTTr/-8S=0rrGc]-2Q9%nR@}blmrm}2qii}#mca1PPkp
mGsb5{X$Z6>(hd[}#mfbcib>51ookr]z^+G4GEdxIu0?X@qNPl[bAZ{1PXq%b(!XX2lm<a008#$0rrl5ciahH]8xp4[C-W)5=?>f
9rl]R0@@J9[=eB+[bAQ)!C]jw0SSVf8VQuF4/^auiSOKDj]^.C}V3u<4GMe3008cX2(>kh4/=>n@R#o+2(@oJjoc2{%nR&[<P1PD
NG8WO1PXJ33&{na5DI?g0@$1P4/?1S2($29769N#]z!1N0rz]{2(%Y0>(p5I]zYK95DAaq5c8!j)/hby@R[8x3&*nc]8FK=696P:
.2SA[jodFzble>!@@pNH6-.ej1{0JW]z!mU76apjrSIE=3ip58[bCrD[=eaU9@#ru3&*Ch{5BW:2MMTXh301yeDvKac&:+T@qORO
blf$e4GLO&>(o/B0rz@}y5)S23igFm]8xKb)eF*v4fcIh2(>kh]z!^?0ST$Q3&].}c&=mccJB>Y}2rFS763t{5=?d}>kT&G0rA8#
gxm{=4GEBF(&dv[]zZrv}#uY@2MLeh[bJv^001RK4fle5aPRGvec3s-[=7SI763k)4GMk5<P1VF}tZA[h2){.1oo[K(hH+:@R[hA
*Yd6G1]]bk<]tkT@qN/r76agg7xuz{jPDe@)eGcE6Ax(*2(%R$<P1&K}#uV}ecaf0)F!{w&S5-N001hy+(v.y1PPbm!C/^O@R)(r
*YdcI0%52]j]=n%>L)*Faok1l5=?+c*5z6M}tQD}huqUn<O}ju*5Hjm4fd^R^F@}u1]]?E.V6Yr3JH+s8#%1t}V0=1lJwqg>(i*D
9@[q37Y-+0*5ziQ@@q#$w=J[M3JJc^=&r8aj]=n%KPkaQ2lsz@KPcQb5DB0Pz#R6.OC#7V2MBq]<O}KD9SOUf0@$))Y8KR/>(h.8
=&ovi(hJTw2MAuPaPI@K[=6v8b(!?-&R%@04flk7vf17xDi0Zt9SN2S7xsQs7YU6D[=6^k5=:0N&qUb7j]>S.xAetsdfe/oh2[3+
2MLhi6Aw*E[bBWl@R#D*aonLz9SOw78#{]T761sm8uxTl}U}ui9rmL?}tQW19SNz+*Y4Y.7xA}7cJBhF4fc+o6AwTz@@jbw%nRJ!
lic=W7YXBN5=-)K7xsQs769U1@R)DfaoiR^%nRM/}tZ6^<nPR&4GM50a]?YB695jp7xs{B2ML?A0S.@]kl7&!1]]8j3ig[y6-!pl
901<}@@iua8VQ(U0rzG^{X$r}>L(4)3JP@38VP%u4GMId82%)w5c9BB0%5u2iSGG!@qORO5DApv5cg[[9@$:e0rri48VQGJ0%4G-
0rz6T]zYf#4/(Re6-!7f4GL$$8upVQ82$rI0SS=i82$0z(hQCR0STkv69dz0bMMT10SS=i7YUiH3JP@30@@r30SSu63JQe98uxma
@R$WMcibj&8uo%w%nJ=k*5zcO/-b1M2MLLs0rsev{X#]E}U{{6dGxCG695amRVfV%902)o3JH?u(&l+WASD1pblhcLcJJ/s)eIzj
QYqznK]FbQ1PW=^0STqxcih:0(&kDlc&&(s002)%u&JH]tlaT46-^.5v/DGf69lkP2lkCr{X$Q3}2rnMO=wG^a]]HW(&eHo{Y5tm
&q*v!}#mrf)/9H(2lqNuo91+*0ST!L0%4V!/8JL=?2DTs}2xWWa]]%?}2q-xY-mN5Tn+@{]z!N+901W(?t=*v}V36+@@o$q<O].<
5cddUdffnB@R)f7@@pZL}#uG(%nL*]}2yl>%nJ]oiSH(mg63>A@R)xd]z!H-@R#(%{X#/B9SUB72lkFssoaJ:0rz#@8#{SL>kLF.
1PO@h0S.M!?#ASO0S.&(KPm3m0rup6@qNDh{5t3)%nJu8[C?LH2MTY20S.()4GG(p>L$wT695Ky&R$qa[=eQ*0S.rY}#uS{0S-b$
4GMt8]-aK.@@i31[=eK!]zXZ*0S.#{}tZD]0S-5@9@(MD0S-b$}2pT28VY*o2lj=80089W@@ic40%5r10rri42lqyo@qV=@2(%&4
k(*-X@R#u^}#l<2008G/?#J@X@@r2#0SSo4r@&9%>(gR.1ov]<{X$o{0rAc09SUNb761Nt%nJu8{wUf]VhT>90S.lW{X$o{1owG4
h2#>u}2pr]}U}08@@i620SSi20ry*M@qV-}0rAc05=-7na]&}&0@@Vd{5tc{6-Xmm007HF@R#/}@@ic43igUr}V3P}0STet8VP%u
6-^[a007QI2(%-1}tQP#]z^OB}2wRs1owG3*5HWzHw{@E008l.5chLa2MTn(VhUmk[=d[O5=+A2f-ZIs!C]NG)/a^q]z!pV000xb
8uo^r@@i=m0rrJd+(m!C1{1t@}U}(x]-aQ:@@iAc:n+r4)F)4.1owb{CMm^B}2pT20rw}}2MK]a@@q@%6Awak]-aZ^}#l)3cianJ
6-XTx0rx7#1POM61onD5<O]+>1{1Y61]]5i8#{AFi@]rX{X$G$3igOp]8X^?a]}cj*YcQt3igzkso5Qb0SSu61{0lN5DAswP8[S+
Pz{hq3JH+s8#{-Oa]}&EFbYSK0ST.J@@q@%1{1e)m/T>o@qNue}2p{a&@oz!uJgVs3iiM@2MT&6}#uJ)WeSt<]z!:*@@i]q&@o.[
Y-eAv008fY@R)641PXM41]]Ox@@q#$2MLzo!bPyD>(h1<}#nXS0@@Sc2lj/9IVr}Y{wUo@1op4O@R)i8X=pT*%nLZ(2lj(bWe]B&
6-!4f}tUjf5=.}jnb?MG0SZHB5DA*K6-Xso}2KE@aohDy)eJQQ7xs:w-SafZgYF3!0rs>P]8FZ?@qVr!c&?f+bll)a%nJi46-Xyq
-@uCE}#s+q]z!^?0rz->/z<>g3io=0[bA^@Hx4FT{5uoq2ML8eMJ4o(<P0K9.u1fELL#f{>(h4>.V78CJSr5V%nJJce=VpW7Y.8C
zVB2x8VYj7@R$*Q+L%3((I&dg2([3aRVd58(&kJnI2YNoe=Wf$[=6EbfAq<*sPyU^1owD2OC%Aaa]{3<qVP>#7Y:jdc&&]t}U}@z
>L(w01PXe]{X$W5)eM[Yn=RM+{Ya4?[C:*ne=VyZirg@q1ou)I{X#ikble$?KPre@7xBphh2[f/k(.=5)eEB[0@%$O]8xd0)F^y>
aoqutzu968{wWbMcJKeCdGy^}1PO@h8VQ-Qblfa(8upiD7xsBnj]=&d8up9A3&*+q1]{dN[=5%%(hH?=d//LFBPym$}#nINcij5B
e=Wp13igOp8upMN8VRb-ec3aV4GDXkgYO<53igCl4GDOh5DBuZ?V0YU(&l.V4GDFeBo0S/[=7xBcii=tb(/4/3igLo0rrVh[bB^o
c&<nD2MTh<d/Z<}3ip271ow5[82%{xY8R^f]-asU>kL?&B]ZC2?2yvOc&&Pk9SMox5=?.b<]kF:?V2qgeDt}O834.S9SNI!aPQK4
so66oN/v{r&@vBaoAmDXzu5(2rr9QhXC]w9pxg>85DG9oFD6rZ]z^8n(hJQvkMG^yN/us^ui0j<<nT(lli4L%5ca/)+(oH19@[F8
Cl3B#l&ZA>l&Y*V3JINPfAr3(4/^^N{5uPz7xtrMqVMW]dGy7Y9SNq.cia[-@@J5{68zRn@Tn(90@et*0%eJ32M:&b0rJo02l0P-
02$$q0%FG62L!o8}%s7[{YzGw2NZE*}3)fb2M$8g3>q>k]79O6@@q{v{W[p*}t}=zbN<8f1TiEA2)6C]]9B%(6.y?#1q.ap@Qx^?
[cpcE5ch>x0T!D21{bhn}#)@v0%]51@%n5$2)6&a2]SEm@rio60@&Df}q-22)G@Q!8U:ym1q8mv00SYm}2QP@1pj/1@rP[h0%/to
4*Jgn1oO5@@Srk/0%eJc{YxZ=.4cLH@s]CB1]m][]At18]7J!g@#}gw}U?Aq@})A^}UG{Q}2HA%1o[-5@qVW2@pZK8@}VM&@@rA9
f7X]700J/s}Z.Zy@@AD0%nrc677*Az]-$u-3NtuE}$]jF1Q>CB}@[BS0SSA24HiBH0sYhv1][(h4g0dJ1{+Lp2N7hj5cJKL0r&Ak
00JA72)Hta0rr930%O(i}2H3:3-<Hg3iykc@S9Ge]z]Zf}t[Lm@S8&#2laM43ioL>{4YQf0RDHV}Vc{51{1U{0RNcc1m(N3@@Ar7
Y8h:61Q15/0vvZN@@8@}@q^l73k0do}4ggi0T/zp1QTh)6yMb81{ULh%mL:^5DhIl1n0i2@SSl80$DdF83y5L3h<U}}#VS>@162i
@@S]o3KugP{.i/j2lB@e1qyC7].X*)3KM?n}u)ci0%feg4*-4l0Srfa1{tkn@%4/*@}#=#1pttn}rXZ%00qM*]Bqca@Vqvy}T::*
5^e*G3<VH%}tyu<2l+zr2MTw&>k)7f0r-o}@r%8l}34Vw].V35}sayT2MB8%}3MA/-q*hJ@%G5r2k!i3@@@x11}Hzb@T/h51p22f
3ifL{?2FC}2LefJ}#N03{w><4[=dwz1]eo1@RMY#@sN&^}sK{?2M+2h}2gj3}#M%58vlGh}viz%2N*Rj}#Wlb843op[=/3?3I1Yd
0Szr!2NQz71@4BA@ryZG2(SV:1PO(q1)(=}}V3V}{3&z35FU0o@q^623>0ja@@APhYA4)80rAc400i2#0S&i6-qybz1OI)d}#D-@
@q=o/0#8al@2kU50$khd1Q+qo<N&VW0rr6h2(s]p@@q($4YY:j0%nM3@Srf300Job2lU2500Jxb0@&o60@}xW2la/v]wy5I2)7zk
]9aNW6-F7v[+SQ+2){>x1qqmC0s/5p%mVA#@@Stc{6R000TX}#1]!V1@@iu9V?KO21{kRG09Pu#%f{XQ1oFJ53Jo]3@{{i[0T]ei
1nrMg@%XC*1qQ}g2m.mr1PWoQ7XFNO3e=3#{X+6[&UzH]Y7D45apn8G7X^$fH3FZrEdvmpywv&eG.2fya>uR)kj5sHqv9s6<pIv(
KnYaUg9cz}amxgepXT[?&P{Kz?spKBrRcm<eB-YtBO#gssptffu&*rd3Ijq$1pa#ch7[}fsNu7/9VUjXyukA{+ME[C?UEiKsPFH5
dh0c{}UX.O<lMWh&mmqz{U32S4gS<b0]sLg&pxzs3i/w#5C=[l?u0]([^$J:7Z/l^-SdEV>(}T.TP4-b@[^I:)geXh>(gFH}mVW%
@{{Kf(FAiY3w4<!{w(xx3jWjF@)qbN7Xm.d6xN{j%nz:00@AV6{-fbm5DIOa<M^0L8s)X2huB1h}Q(+#6=(AD{%O{B&)5b0*xi0g
eHye&((1K?8TcX:*y+Fh^fHA(5C^D$4Ukfk><@@S{4!BB1]]CB{ve.98$26U5!B^r)^*kF{w26!)d{>/2mQ$t0tkCj{uid-]8nyY
}%Ts/4GNmh@{/B={Xed=93UE]2o@443dYf$7.Cc%)=TYE3g/d}@[F8b&{fwc(LoKw{yvGj.rZW/8t:yy]c1Ry3It8w{s{b&*vmJi
@}lBk3It5n?u9%76yWQ)(gB]N0qNlf^GON=>MVRq0%Pes@qk:S?TyNm]:I=t{vn+g3>B3u0s[]q[+vQ]}umii8t:EbgYdQt1k-UL
4&K{I}%9RN[z>kZ&@>LD}VDD{2>Oc2%nhx!0SqS!}$*f<}#DM#{4Op*2MBO{(bAY39Rf-%pYQ8k4FIj?bPkwl{q4T*&?^Nw{5r2t
aS.ac].W}/)EQRX2gS}F}1+Q99pJsC1)=G./7BX3.2:Pp!bPEF-Sb#s2(aD15D-1ksnS3$3KM>lkN^X[^fP^Man(fs1oFM6@r992
&So8W3h%]7Y7D45y6K.s}#M]^}#u@(1nzu*@}VP>1VmBX5BGcd8vuu>9Q#Sjckl}9fWy{D0r9$-9qdU{Htk.]FUg3*UO+y1QZmwl
2ri*)i1#r87zb{x8t^$H0o=UCGa$Ee7+RiP.UYc28yxU{fuBy5v:t>tbkKuKa#B(I*qiy<eU&ZBUjY)p3!>^x!Hw#X5F:aeQYsf[
e7X4H?c+^rfGaE&F=dXo74:]:1rG5kJ#dMZ6-VCdez%sA7H8E?gbKK)F+}Xm>np}ed/fHToW1]T83*>Eag>B)0z4+AbQ8sLN^-YB
ARYH{]%(({@:$OH2m5>@g22NM1A5$/eI%4gIvyH8qtyg>N^ZpRHv>JCo=TilwYaMF=J0}B?qFtkB}BYO2mgwgL*GEg76T:sg$?{e
cJ<zHamYyhIW6jZNB}Mt3f9(7W&TSw7-RVQ?+0.K000000000000000000000000000000000000000000000000000000000000
gZ0^U000000000000000000000000000000000000000000000000000000000000000000000000000
)NN3U";

static constexpr int MAX_FT_DIM = 512;
static constexpr int MAX_H_DIM = 128;
static constexpr int MAX_PLY = 96;
static constexpr int SCORE_INF = 32000;
static constexpr int SCORE_WIN = 30000;
static constexpr int SCORE_WIN_BOUND = 29000;
static constexpr uint8_t TARGET_FREE = 9;
static constexpr uint8_t NO_MOVE = 255;
static constexpr uint16_t WIN_LINES[8] = {
  0b000000111, 0b000111000, 0b111000000,
  0b001001001, 0b010010010, 0b100100100,
  0b100010001, 0b001010100
};
static constexpr int CELL_W[9] = {3, 2, 3, 2, 4, 2, 3, 2, 3};
static constexpr int MACRO_W[9] = {30, 22, 30, 22, 44, 22, 30, 22, 30};
static constexpr uint8_t MV_MB[81] = {
  0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,
  3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,
  6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8
};
static constexpr uint8_t MV_LC[81] = {
  0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7,8,
  0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7,8,
  0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7,8
};

static uint8_t WIN512[512];
static uint16_t THREAT_CELLS[512];
static uint8_t BLOCKED_LINES[512];
static uint8_t HAS1_LINES[512];
static uint8_t HAS2_LINES[512];
static int REDUCTION_TABLE[MAX_PLY][82];
static uint64_t Z_CELL[2][81];
static uint64_t Z_MACRO[3][9];
static uint64_t Z_TARGET[10];
static uint64_t Z_STM;

static inline int64_t now_us() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000LL + ts.tv_nsec / 1000LL;
}

static inline uint64_t splitmix64(uint64_t& s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_tables() {
  for (uint32_t m = 0; m < 512; ++m) {
    uint8_t w = 0, bl = 0, h1 = 0, h2 = 0;
    uint16_t thr = 0;
    for (int i = 0; i < 8; ++i) {
      uint16_t lm = WIN_LINES[i];
      int c = popcount(m & lm);
      if (c > 0) {
        bl |= (uint8_t)(1u << i);
        h1 |= (uint8_t)(1u << i);
      }
      if (c == 2) {
        h2 |= (uint8_t)(1u << i);
        thr |= (uint16_t)(lm & ~m);
      }
      if (c == 3) w = 1;
    }
    WIN512[m] = w;
    THREAT_CELLS[m] = thr;
    BLOCKED_LINES[m] = bl;
    HAS1_LINES[m] = h1;
    HAS2_LINES[m] = h2;
  }
  uint64_t seed = 0x51A7F00D12345678ULL;
  for (int s = 0; s < 2; ++s)
    for (int c = 0; c < 81; ++c) Z_CELL[s][c] = splitmix64(seed);
  for (int k = 0; k < 3; ++k)
    for (int b = 0; b < 9; ++b) Z_MACRO[k][b] = splitmix64(seed);
  for (int t = 0; t < 10; ++t) Z_TARGET[t] = splitmix64(seed);
  Z_STM = splitmix64(seed);
  for (int d = 0; d < MAX_PLY; ++d) {
    for (int m = 0; m < 82; ++m) {
      if (d <= 1 || m <= 1) REDUCTION_TABLE[d][m] = 0;
      else REDUCTION_TABLE[d][m] = max(0, (int)(0.95 + log((double)d) * log((double)m) / 1.45));
    }
  }
}

struct NN3UNetwork {
  bool loaded = false;
  uint32_t version = 2, flags = 0;
  int primary_dim = 0, ft_dim = 0, num_heads = 0;
  int l1_dim = 0, l2_dim = 0, l3_dim = 0;
  int ft_concat = 0, l1_pad = 0, l2_pad = 0, l3_pad = 0;
  int qa = 255, qb = 64, out_scale = 400;
  bool screlu = true, use_pairwise = false, residual_l2_l3 = false, use_tactical = true;
  int grid_mask = 1, num_grids = 1, total_cells = 81, total_mbs = 9;
  int target_local_offset = 162, macro_offset = 180, threat_offset = 236, tactical_offset = 314;

  vector<int16_t> ft_w_buf;
  alignas(64) int16_t ft_bias[MAX_FT_DIM]{};
  vector<int16_t> l1_w;
  alignas(64) int32_t l1_b[MAX_H_DIM]{};
  vector<int16_t> l2_w;
  alignas(64) int32_t l2_b[MAX_H_DIM]{};
  vector<int16_t> l3_w;
  alignas(64) int32_t l3_b[MAX_H_DIM]{};
  alignas(64) int16_t out_w[MAX_H_DIM]{};
  int32_t out_b = 0;

  static inline uint16_t rd16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
  }
  static inline uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
  }
  static inline size_t align64(size_t off) {
    return (off + 63u) & ~63u;
  }
  static inline int pad16(int d) {
    return (d + 15) & ~15;
  }
  inline const int16_t* ft_row(int idx) const {
    return ft_w_buf.data() + (size_t)idx * (size_t)ft_dim;
  }

  void load_from_z85(const char* z85) {
    static const int8_t T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,68,-1,84,83,82,72,-1,75,76,70,65,-1,63,62,69,
       0, 1, 2, 3, 4, 5, 6, 7, 8, 9,64,-1,73,66,74,71,
      81,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,
      51,52,53,54,55,56,57,58,59,60,61,77,-1,78,67,-1,
      -1,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,
      25,26,27,28,29,30,31,32,33,34,35,79,-1,80,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    loaded = false;
    size_t slen = strlen(z85);
    vector<uint8_t> raw;
    raw.reserve((slen / 5) * 4 + 16);
    int cnt = 0;
    uint32_t val = 0;
    for (const unsigned char* p = (const unsigned char*)z85; *p; ++p) {
      int8_t d = T[*p];
      if (d < 0) continue;
      val = val * 85u + (uint32_t)d;
      if (++cnt == 5) {
        raw.push_back((uint8_t)(val >> 24));
        raw.push_back((uint8_t)(val >> 16));
        raw.push_back((uint8_t)(val >> 8));
        raw.push_back((uint8_t)(val));
        val = 0;
        cnt = 0;
      }
    }
    if (raw.size() < 128) return;
    if (raw[0] != 'N' || raw[1] != 'N' || raw[2] != '3' || raw[3] != 'U') return;

    version = rd32(raw.data() + 4);
    flags = rd32(raw.data() + 12);
    primary_dim = (int)rd16(raw.data() + 16);
    ft_dim = (int)rd16(raw.data() + 18);
    num_heads = (int)rd16(raw.data() + 20);
    l1_dim = (int)rd16(raw.data() + 22);
    l2_dim = (int)rd16(raw.data() + 24);
    l3_dim = (int)rd16(raw.data() + 26);
    qa = (int)rd32(raw.data() + 28);
    qb = (int)rd32(raw.data() + 32);
    out_scale = (int)rd32(raw.data() + 36);
    grid_mask = (version <= 1) ? 7 : (raw[72] ? (int)raw[72] : 7);

    if (ft_dim <= 0 || ft_dim > MAX_FT_DIM || (ft_dim & 31) != 0) return;
    if (l1_dim <= 0 || l1_dim > MAX_H_DIM || l2_dim <= 0 || l2_dim > MAX_H_DIM || l3_dim <= 0 || l3_dim > MAX_H_DIM) return;
    if (num_heads < 1 || num_heads > 3 || qa <= 0 || qb <= 0 || !(grid_mask & 1)) return;

    screlu = (flags & 1u) != 0;
    use_pairwise = (flags & 2u) != 0;
    residual_l2_l3 = ((flags & 4u) != 0) && (l2_dim == l3_dim);
    use_tactical = (flags & 8u) != 0;

    num_grids = popcount((uint32_t)grid_mask);
    total_cells = ((grid_mask & 1) ? 81 : 0) + ((grid_mask & 2) ? 256 : 0) + ((grid_mask & 4) ? 625 : 0);
    total_mbs = ((grid_mask & 1) ? 9 : 0) + ((grid_mask & 2) ? 16 : 0) + ((grid_mask & 4) ? 25 : 0);
    target_local_offset = 2 * total_cells;
    macro_offset = 2 * total_cells + 2 * total_mbs;
    threat_offset = macro_offset + 4 * total_mbs + 20 * num_grids;
    tactical_offset = threat_offset + 6 * total_mbs + 24 * num_grids;

    ft_concat = use_pairwise ? ft_dim : 2 * ft_dim;
    l1_pad = pad16(l1_dim);
    l2_pad = pad16(l2_dim);
    l3_pad = pad16(l3_dim);

    size_t off = 128;
    auto read_ok = [&](size_t bytes) -> const uint8_t* {
      off = align64(off);
      if (off + bytes > raw.size()) return nullptr;
      const uint8_t* ptr = raw.data() + off;
      off += bytes;
      return ptr;
    };

    const uint8_t* p_ft_w = read_ok((size_t)primary_dim * (size_t)ft_dim * 2u);
    const uint8_t* p_ft_b = read_ok((size_t)ft_dim * 2u);
    const uint8_t* p_l1_w = read_ok((size_t)num_heads * (size_t)l1_dim * (size_t)ft_concat);
    const uint8_t* p_l1_b = read_ok((size_t)num_heads * (size_t)l1_dim * 4u);
    const uint8_t* p_l2_w = read_ok((size_t)num_heads * (size_t)l2_dim * (size_t)l1_dim);
    const uint8_t* p_l2_b = read_ok((size_t)num_heads * (size_t)l2_dim * 4u);
    const uint8_t* p_l3_w = read_ok((size_t)num_heads * (size_t)l3_dim * (size_t)l2_dim);
    const uint8_t* p_l3_b = read_ok((size_t)num_heads * (size_t)l3_dim * 4u);
    const uint8_t* p_out_w = read_ok((size_t)num_heads * (size_t)l3_dim);
    const uint8_t* p_out_b = read_ok((size_t)num_heads * 4u);
    if (!p_ft_w || !p_ft_b || !p_l1_w || !p_l1_b || !p_l2_w || !p_l2_b || !p_l3_w || !p_l3_b || !p_out_w || !p_out_b)
      return;

    ft_w_buf.assign((size_t)primary_dim * (size_t)ft_dim, 0);
    memcpy(ft_w_buf.data(), p_ft_w, (size_t)primary_dim * (size_t)ft_dim * 2u);
    memset(ft_bias, 0, sizeof(ft_bias));
    memcpy(ft_bias, p_ft_b, (size_t)ft_dim * 2u);

    const int8_t* s_l1_w = (const int8_t*)p_l1_w;
    l1_w.assign((size_t)l1_dim * (size_t)ft_concat, 0);
    for (int j = 0; j < l1_dim; ++j)
      for (int i = 0; i < ft_concat; ++i)
        l1_w[(size_t)j * ft_concat + i] = s_l1_w[(size_t)j * ft_concat + i];
    memset(l1_b, 0, sizeof(l1_b));
    memcpy(l1_b, p_l1_b, (size_t)l1_dim * 4u);

    const int8_t* s_l2_w = (const int8_t*)p_l2_w;
    l2_w.assign((size_t)l2_dim * (size_t)l1_pad, 0);
    for (int j = 0; j < l2_dim; ++j)
      for (int i = 0; i < l1_dim; ++i)
        l2_w[(size_t)j * l1_pad + i] = s_l2_w[(size_t)j * l1_dim + i];
    memset(l2_b, 0, sizeof(l2_b));
    memcpy(l2_b, p_l2_b, (size_t)l2_dim * 4u);

    const int8_t* s_l3_w = (const int8_t*)p_l3_w;
    l3_w.assign((size_t)l3_dim * (size_t)l2_pad, 0);
    for (int j = 0; j < l3_dim; ++j)
      for (int i = 0; i < l2_dim; ++i)
        l3_w[(size_t)j * l2_pad + i] = s_l3_w[(size_t)j * l2_dim + i];
    memset(l3_b, 0, sizeof(l3_b));
    memcpy(l3_b, p_l3_b, (size_t)l3_dim * 4u);

    const int8_t* s_out_w = (const int8_t*)p_out_w;
    memset(out_w, 0, sizeof(out_w));
    for (int i = 0; i < l3_dim; ++i) out_w[i] = s_out_w[i];
    memcpy(&out_b, p_out_b, 4u);

    loaded = true;
  }

  static inline int32_t dot_i16_avx2(const int16_t* __restrict a, const int16_t* __restrict b, int len) {
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < len; i += 16) {
      __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
      __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
      sum = _mm256_add_epi32(sum, _mm256_madd_epi16(va, vb));
    }
    __m128i lo = _mm256_castsi256_si128(sum);
    __m128i hi = _mm256_extracti128_si256(sum, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
    return _mm_cvtsi128_si32(s);
  }

  inline int16_t act_scalar(int32_t pre) const {
    if (pre <= 0) return 0;
    int32_t c = (qb == 64) ? (pre >> 6) : (pre / qb);
    if (c >= qa) c = qa;
    return screlu ? (int16_t)((c * c) / qa) : (int16_t)c;
  }

  inline void linear_act(const int16_t* __restrict in_v, int in_pad,
                         const int16_t* __restrict w, const int32_t* __restrict b,
                         int16_t* __restrict out_v, int out_dim, int out_pad) const {
    for (int j = 0; j < out_dim; ++j) {
      int32_t pre = dot_i16_avx2(in_v, w + (size_t)j * in_pad, in_pad) + b[j];
      out_v[j] = act_scalar(pre);
    }
    for (int j = out_dim; j < out_pad; ++j) out_v[j] = 0;
  }

  inline int evaluate(const int16_t* __restrict acc_stm, const int16_t* __restrict acc_nstm) const {
    alignas(64) int16_t ft_vec[2 * MAX_FT_DIM];
    if (qa == 255) {
      const __m256i z = _mm256_setzero_si256();
      const __m256i v255 = _mm256_set1_epi16(255);
      const __m256i magic16 = _mm256_set1_epi16((short)0x8081);
      if (use_pairwise) {
        const int half = ft_dim >> 1;
        for (int i = 0; i < half; i += 16) {
          __m256i sa = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(acc_stm + i)), z), v255);
          __m256i sb = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(acc_stm + half + i)), z), v255);
          if (screlu) sa = _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_mullo_epi16(sa, sa), magic16), 7);
          __m256i sp = _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_mullo_epi16(sa, sb), magic16), 7);
          _mm256_store_si256((__m256i*)(ft_vec + i), sp);

          __m256i na = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(acc_nstm + i)), z), v255);
          __m256i nb = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(acc_nstm + half + i)), z), v255);
          if (screlu) na = _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_mullo_epi16(na, na), magic16), 7);
          __m256i np = _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_mullo_epi16(na, nb), magic16), 7);
          _mm256_store_si256((__m256i*)(ft_vec + half + i), np);
        }
      } else {
        for (int i = 0; i < ft_dim; i += 16) {
          __m256i s = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(acc_stm + i)), z), v255);
          __m256i n = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(acc_nstm + i)), z), v255);
          if (screlu) {
            s = _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_mullo_epi16(s, s), magic16), 7);
            n = _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_mullo_epi16(n, n), magic16), 7);
          }
          _mm256_store_si256((__m256i*)(ft_vec + i), s);
          _mm256_store_si256((__m256i*)(ft_vec + ft_dim + i), n);
        }
      }
    } else {
      auto act_f = [&](int v) -> int16_t {
        int c = v <= 0 ? 0 : (v >= qa ? qa : v);
        return screlu ? (int16_t)((c * c) / qa) : (int16_t)c;
      };
      if (use_pairwise) {
        const int half = ft_dim >> 1;
        for (int i = 0; i < half; ++i) {
          int sa = act_f(acc_stm[i]), sb = clamp((int)acc_stm[half + i], 0, qa);
          int na = act_f(acc_nstm[i]), nb = clamp((int)acc_nstm[half + i], 0, qa);
          ft_vec[i] = (int16_t)((sa * sb) / qa);
          ft_vec[half + i] = (int16_t)((na * nb) / qa);
        }
      } else {
        for (int i = 0; i < ft_dim; ++i) {
          ft_vec[i] = act_f(acc_stm[i]);
          ft_vec[ft_dim + i] = act_f(acc_nstm[i]);
        }
      }
    }

    alignas(64) int16_t h1[MAX_H_DIM];
    alignas(64) int16_t h2[MAX_H_DIM];
    alignas(64) int16_t h3[MAX_H_DIM];

    linear_act(ft_vec, ft_concat, l1_w.data(), l1_b, h1, l1_dim, l1_pad);
    linear_act(h1, l1_pad, l2_w.data(), l2_b, h2, l2_dim, l2_pad);
    linear_act(h2, l2_pad, l3_w.data(), l3_b, h3, l3_dim, l3_pad);

    if (residual_l2_l3) {
      for (int i = 0; i < l3_pad; i += 16) {
        __m256i v3 = _mm256_load_si256((const __m256i*)(h3 + i));
        __m256i v2 = _mm256_load_si256((const __m256i*)(h2 + i));
        _mm256_store_si256((__m256i*)(h3 + i), _mm256_add_epi16(v3, v2));
      }
    }

    int32_t raw_i32 = dot_i16_avx2(h3, out_w, l3_pad) + out_b;
    return (int)(((int64_t)raw_i32 * (int64_t)out_scale) / ((int64_t)qa * (int64_t)qb));
  }
};

static NN3UNetwork NET;

struct alignas(64) CellAccumulator {
  int16_t v[2][MAX_FT_DIM];
};

struct AccDelta {
  uint8_t mv, s, is_pass;
};

struct Undo {
  uint64_t hash;
  uint16_t macro_x, macro_o, macro_d, thr0, thr1;
  uint8_t target, mb, lc;
};

struct ScoredMove {
  uint8_t mv;
  int32_t sc;
};

struct Position {
  uint16_t boards[2][9]{};
  uint16_t macro[2]{};
  uint16_t macro_draw = 0;
  uint16_t thr_mb[2]{};
  uint8_t stm = 0;
  uint8_t target = TARGET_FREE;
  uint8_t ply = 0;
  uint8_t stone_cnt = 0;
  uint64_t hash = 0;
  CellAccumulator acc_stack[MAX_PLY + 6];
  AccDelta delta_stack[MAX_PLY + 6];
  uint8_t acc_dirty[MAX_PLY + 6]{};
  int acc_ply = 0;

  void reset() {
    memset(boards, 0, sizeof(boards));
    macro[0] = macro[1] = macro_draw = 0;
    thr_mb[0] = thr_mb[1] = 0;
    stm = 0;
    target = TARGET_FREE;
    ply = 0;
    stone_cnt = 0;
    hash = Z_TARGET[TARGET_FREE];
    acc_ply = 0;
    acc_dirty[0] = 0;
    if (NET.loaded) {
      memcpy(acc_stack[0].v[0], NET.ft_bias, (size_t)NET.ft_dim * 2u);
      memcpy(acc_stack[0].v[1], NET.ft_bias, (size_t)NET.ft_dim * 2u);
    }
  }

  inline uint16_t closed_macro() const { return macro[0] | macro[1] | macro_draw; }

  inline bool is_legal(uint8_t mv) const {
    if (mv >= 81) return false;
    uint8_t mb = MV_MB[mv], lc = MV_LC[mv];
    if (target < 9) {
      if (mb != target) return false;
    } else {
      if ((closed_macro() >> mb) & 1u) return false;
    }
    return !(((boards[0][mb] | boards[1][mb]) >> lc) & 1u);
  }

  static inline void add_ft_row(int16_t* __restrict dst, const int16_t* __restrict src, int dim) {
    for (int i = 0; i < dim; i += 16) {
      __m256i a = _mm256_load_si256((const __m256i*)(dst + i));
      __m256i b = _mm256_loadu_si256((const __m256i*)(src + i));
      _mm256_store_si256((__m256i*)(dst + i), _mm256_add_epi16(a, b));
    }
  }

  inline void sync_acc() {
    if (!NET.loaded || !acc_dirty[acc_ply]) return;
    int p = acc_ply;
    while (p > 0 && acc_dirty[p]) --p;
    const int dim = NET.ft_dim;
    const int opp_off = NET.total_cells;
    while (p < acc_ply) {
      const int next_p = p + 1;
      memcpy(acc_stack[next_p].v[0], acc_stack[p].v[0], (size_t)dim * 2u);
      memcpy(acc_stack[next_p].v[1], acc_stack[p].v[1], (size_t)dim * 2u);
      const AccDelta& d = delta_stack[next_p];
      if (!d.is_pass) {
        if (d.s == 0) {
          add_ft_row(acc_stack[next_p].v[0], NET.ft_row(d.mv), dim);
          add_ft_row(acc_stack[next_p].v[1], NET.ft_row(opp_off + d.mv), dim);
        } else {
          add_ft_row(acc_stack[next_p].v[1], NET.ft_row(d.mv), dim);
          add_ft_row(acc_stack[next_p].v[0], NET.ft_row(opp_off + d.mv), dim);
        }
      }
      acc_dirty[next_p] = 0;
      p = next_p;
    }
  }

  inline void make_move(uint8_t mv, Undo& u) {
    const uint8_t mb = MV_MB[mv], lc = MV_LC[mv];
    const uint16_t mbit = (uint16_t)(1u << mb);
    u = {hash, macro[0], macro[1], macro_draw, thr_mb[0], thr_mb[1], target, mb, lc};
    const uint8_t s = stm, opp = s ^ 1;
    boards[s][mb] |= (uint16_t)(1u << lc);
    uint64_t h = hash ^ Z_CELL[s][mv] ^ Z_TARGET[target] ^ Z_STM;
    uint16_t occ = (boards[0][mb] | boards[1][mb]) & 0x1FFu;
    if (WIN512[boards[s][mb]]) {
      macro[s] |= mbit;
      h ^= Z_MACRO[s][mb];
      thr_mb[0] &= (uint16_t)~mbit;
      thr_mb[1] &= (uint16_t)~mbit;
    } else if (occ == 0x1FFu) {
      macro_draw |= mbit;
      h ^= Z_MACRO[2][mb];
      thr_mb[0] &= (uint16_t)~mbit;
      thr_mb[1] &= (uint16_t)~mbit;
    } else {
      uint16_t emp = (uint16_t)(~occ & 0x1FFu);
      if (THREAT_CELLS[boards[0][mb]] & emp) thr_mb[0] |= mbit; else thr_mb[0] &= (uint16_t)~mbit;
      if (THREAT_CELLS[boards[1][mb]] & emp) thr_mb[1] |= mbit; else thr_mb[1] &= (uint16_t)~mbit;
    }
    const uint8_t next_t = ((closed_macro() >> lc) & 1u) ? TARGET_FREE : lc;
    target = next_t;
    hash = h ^ Z_TARGET[next_t];
    stm = opp;
    ++ply;
    ++stone_cnt;
    ++acc_ply;
    delta_stack[acc_ply] = {mv, s, 0};
    acc_dirty[acc_ply] = 1;
  }

  inline void unmake_move(const Undo& u) {
    --ply;
    --stone_cnt;
    --acc_ply;
    stm ^= 1;
    boards[stm][u.mb] ^= (uint16_t)(1u << u.lc);
    macro[0] = u.macro_x;
    macro[1] = u.macro_o;
    macro_draw = u.macro_d;
    thr_mb[0] = u.thr0;
    thr_mb[1] = u.thr1;
    target = u.target;
    hash = u.hash;
  }

  inline void make_pass_move(uint8_t& prev_target, uint64_t& prev_hash) {
    prev_target = target;
    prev_hash = hash;
    hash ^= Z_TARGET[target] ^ Z_TARGET[TARGET_FREE] ^ Z_STM;
    target = TARGET_FREE;
    stm ^= 1;
    ++ply;
    ++acc_ply;
    delta_stack[acc_ply] = {0, 0, 1};
    acc_dirty[acc_ply] = 1;
  }

  inline void unmake_pass_move(uint8_t prev_target, uint64_t prev_hash) {
    --ply;
    --acc_ply;
    stm ^= 1;
    target = prev_target;
    hash = prev_hash;
  }

  inline int terminal_status() const {
    if (WIN512[macro[stm ^ 1]]) return -1;
    if (WIN512[macro[stm]]) return 1;
    if ((closed_macro() & 0x1FFu) == 0x1FFu) {
      int my_b = popcount((uint32_t)macro[stm]);
      int op_b = popcount((uint32_t)macro[stm ^ 1]);
      return (my_b > op_b) ? 1 : (op_b > my_b ? -1 : 0);
    }
    return 2;
  }

  inline int gen_moves(ScoredMove* out) const {
    int cnt = 0;
    if (target < 9) {
      uint32_t empty = (~(boards[0][target] | boards[1][target])) & 0x1FFu;
      int base = target * 9;
      while (empty) {
        int lc = countr_zero(empty);
        out[cnt++].mv = (uint8_t)(base + lc);
        empty &= empty - 1u;
      }
      return cnt;
    }
    uint32_t open_mb = (~closed_macro()) & 0x1FFu;
    while (open_mb) {
      int mb = countr_zero(open_mb);
      uint32_t empty = (~(boards[0][mb] | boards[1][mb])) & 0x1FFu;
      int base = mb * 9;
      while (empty) {
        int lc = countr_zero(empty);
        out[cnt++].mv = (uint8_t)(base + lc);
        empty &= empty - 1u;
      }
      open_mb &= open_mb - 1u;
    }
    return cnt;
  }

  inline void add_noncell_features(int persp, int16_t* __restrict acc) const {
    const int dim = NET.ft_dim;
    const int mbs = NET.total_mbs;
    const int ng = NET.num_grids;
    const int own = persp, opp = persp ^ 1;
    const uint16_t own_m = macro[own], opp_m = macro[opp], draw_m = macro_draw;
    const uint16_t closed_m = (uint16_t)(own_m | opp_m | draw_m);

    auto add_f = [&](int idx) {
      if (idx < NET.primary_dim) add_ft_row(acc, NET.ft_row(idx), dim);
    };

    if (target < 9) {
      uint32_t mo = boards[own][target];
      while (mo) { add_f(NET.target_local_offset + countr_zero(mo)); mo &= mo - 1u; }
      uint32_t mp = boards[opp][target];
      while (mp) { add_f(NET.target_local_offset + mbs + countr_zero(mp)); mp &= mp - 1u; }
    }

    const int own_won_base = NET.macro_offset;
    const int opp_won_base = own_won_base + mbs;
    const int draw_base = opp_won_base + mbs;
    const int target_base = draw_base + mbs;
    const int free_move_base = target_base + mbs;
    const int grid_id_base = free_move_base + ng;
    const int own_count_base = grid_id_base + ng;
    const int opp_count_base = own_count_base + 9 * ng;

    uint32_t m = own_m;
    while (m) { add_f(own_won_base + countr_zero(m)); m &= m - 1u; }
    m = opp_m;
    while (m) { add_f(opp_won_base + countr_zero(m)); m &= m - 1u; }
    m = draw_m;
    while (m) { add_f(draw_base + countr_zero(m)); m &= m - 1u; }

    add_f(target < 9 ? (target_base + target) : free_move_base);
    add_f(grid_id_base);

    int own_cnt = popcount((uint32_t)own_m);
    int opp_cnt = popcount((uint32_t)opp_m);
    add_f(own_count_base + min(own_cnt, 8));
    add_f(opp_count_base + min(opp_cnt, 8));

    const int local_own_t1_base = NET.threat_offset;
    const int local_own_fork_base = local_own_t1_base + mbs;
    const int local_opp_t1_base = local_own_fork_base + mbs;
    const int local_opp_fork_base = local_opp_t1_base + mbs;
    const int local_own_dom_base = local_opp_fork_base + mbs;
    const int local_opp_dom_base = local_own_dom_base + mbs;
    const int macro_threat_base = local_opp_dom_base + mbs;
    const int macro_live_base = macro_threat_base + 4 * ng;
    const int macro_imminent_base = macro_live_base + 16 * ng;
    const int uncontested_base = macro_imminent_base + 2 * ng;

    uint16_t local_own_thr_mask = 0, local_opp_thr_mask = 0;
    int own_t_cnt[9]{}, opp_t_cnt[9]{};
    uint32_t open_mb = (~closed_m) & 0x1FFu;
    while (open_mb) {
      int mb = countr_zero(open_mb);
      open_mb &= open_mb - 1u;
      uint16_t bx = boards[own][mb], bo = boards[opp][mb];
      uint8_t own_open = (uint8_t)(~BLOCKED_LINES[bo]);
      uint8_t opp_open = (uint8_t)(~BLOCKED_LINES[bx]);
      int own_live = popcount((uint32_t)(HAS1_LINES[bx] & own_open));
      int opp_live = popcount((uint32_t)(HAS1_LINES[bo] & opp_open));
      int own_t = popcount((uint32_t)(HAS2_LINES[bx] & own_open));
      int opp_t = popcount((uint32_t)(HAS2_LINES[bo] & opp_open));
      own_t_cnt[mb] = own_t;
      opp_t_cnt[mb] = opp_t;
      if (own_t >= 1) {
        add_f(local_own_t1_base + mb);
        local_own_thr_mask |= (uint16_t)(1u << mb);
        if (own_t >= 2) add_f(local_own_fork_base + mb);
      }
      if (opp_t >= 1) {
        add_f(local_opp_t1_base + mb);
        local_opp_thr_mask |= (uint16_t)(1u << mb);
        if (opp_t >= 2) add_f(local_opp_fork_base + mb);
      }
      if (own_live > opp_live) add_f(local_own_dom_base + mb);
      else if (opp_live > own_live) add_f(local_opp_dom_base + mb);
    }

    uint16_t dead_own = (uint16_t)(opp_m | draw_m);
    uint16_t dead_opp = (uint16_t)(own_m | draw_m);
    uint8_t m_own_open = (uint8_t)(~BLOCKED_LINES[dead_own]);
    uint8_t m_opp_open = (uint8_t)(~BLOCKED_LINES[dead_opp]);
    int macro_own_live = popcount((uint32_t)(HAS1_LINES[own_m] & m_own_open));
    int macro_opp_live = popcount((uint32_t)(HAS1_LINES[opp_m] & m_opp_open));
    int macro_own_t = popcount((uint32_t)(HAS2_LINES[own_m] & m_own_open));
    int macro_opp_t = popcount((uint32_t)(HAS2_LINES[opp_m] & m_opp_open));
    uint16_t macro_crit_own = (uint16_t)(THREAT_CELLS[own_m] & ~closed_m & 0x1FFu);
    uint16_t macro_crit_opp = (uint16_t)(THREAT_CELLS[opp_m] & ~closed_m & 0x1FFu);

    if (macro_own_t >= 1) {
      add_f(macro_threat_base + 0);
      if (macro_own_t >= 2) add_f(macro_threat_base + 1);
    }
    if (macro_opp_t >= 1) {
      add_f(macro_threat_base + 2);
      if (macro_opp_t >= 2) add_f(macro_threat_base + 3);
    }
    add_f(macro_live_base + min(macro_own_live, 7));
    add_f(macro_live_base + 8 + min(macro_opp_live, 7));
    if (macro_crit_own & local_own_thr_mask) add_f(macro_imminent_base + 0);
    if (macro_crit_opp & local_opp_thr_mask) add_f(macro_imminent_base + 1);
    if (own_cnt >= 2 && opp_cnt == 0) add_f(uncontested_base + 0);
    else if (opp_cnt >= 2 && own_cnt == 0) add_f(uncontested_base + 1);

    if (NET.use_tactical) {
      const int tb = NET.tactical_offset;
      const bool is_free = (target >= 9) || (((closed_m >> target) & 1u) != 0u);
      if (!is_free) {
        if (own_t_cnt[target] >= 1) {
          add_f(tb + 0);
          if (own_t_cnt[target] >= 2) add_f(tb + 1);
        }
        if (opp_t_cnt[target] >= 1) {
          add_f(tb + 2);
          if (opp_t_cnt[target] >= 2) add_f(tb + 3);
        }
        if ((macro_crit_own >> target) & 1u) add_f(tb + 4);
        if ((macro_crit_opp >> target) & 1u) add_f(tb + 5);
        uint16_t empty_t = (uint16_t)(0x1FFu & ~(boards[0][target] | boards[1][target]));
        if (empty_t) {
          uint16_t send_cl = empty_t & closed_m;
          uint16_t send_op = empty_t & (uint16_t)~closed_m;
          if (send_cl && send_op) add_f(tb + 6);
          else if (send_cl && !send_op) add_f(tb + 7);
        }
      } else {
        int own_win_b = popcount((uint32_t)local_own_thr_mask);
        if (own_win_b >= 1) {
          add_f(tb + 8);
          if (own_win_b >= 2) add_f(tb + 9);
        }
        if (macro_crit_own & local_own_thr_mask) add_f(tb + 10);
        if (local_opp_thr_mask) add_f(tb + 11);
      }
      int bucket = min(((int)stone_cnt * 8) / 81, 7);
      add_f(tb + 12 + bucket);
    }
  }

  inline int heuristic_eval() const {
    const int s = stm, o = s ^ 1;
    int sc = 0;
    for (int mb = 0; mb < 9; ++mb) {
      if ((macro[s] >> mb) & 1u) sc += MACRO_W[mb] * 8;
      else if ((macro[o] >> mb) & 1u) sc -= MACRO_W[mb] * 8;
      else if (!((macro_draw >> mb) & 1u)) {
        if ((thr_mb[s] >> mb) & 1u) sc += 25;
        if ((thr_mb[o] >> mb) & 1u) sc -= 25;
      }
    }
    return sc;
  }

  inline int evaluate() {
    if (!NET.loaded) return heuristic_eval();
    sync_acc();
    alignas(64) int16_t acc_s[MAX_FT_DIM];
    alignas(64) int16_t acc_n[MAX_FT_DIM];
    const int dim = NET.ft_dim;
    const CellAccumulator& ca = acc_stack[acc_ply];
    memcpy(acc_s, ca.v[stm], (size_t)dim * 2u);
    memcpy(acc_n, ca.v[stm ^ 1], (size_t)dim * 2u);
    add_noncell_features(stm, acc_s);
    add_noncell_features(stm ^ 1, acc_n);
    int v = NET.evaluate(acc_s, acc_n);
    return v < -SCORE_WIN_BOUND + 500 ? -SCORE_WIN_BOUND + 500 : (v > SCORE_WIN_BOUND - 500 ? SCORE_WIN_BOUND - 500 : v);
  }

  inline uint16_t macro_threats(int side) const {
    return THREAT_CELLS[macro[side]] & (uint16_t)(~closed_macro() & 0x1FFu);
  }
};

enum Bound : uint8_t { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

struct TTEntry {
  uint32_t key32;
  int16_t score;
  int16_t eval;
  uint8_t move;
  uint8_t depth;
  uint8_t bound_pv;
  uint8_t gen;
};

struct alignas(64) TTBucket {
  TTEntry e[4];
};

static constexpr size_t TT_BUCKETS = 1ULL << 18;
static constexpr size_t TT_MASK = TT_BUCKETS - 1;
static TTBucket TT_TABLE[TT_BUCKETS];

struct TranspositionTable {
  uint8_t generation = 1;
  inline void init() {
    memset(TT_TABLE, 0, sizeof(TT_TABLE));
    generation = 1;
  }
  inline void new_search() { ++generation; }
  inline void prefetch(uint64_t key) const {
    __builtin_prefetch(&TT_TABLE[key & TT_MASK]);
  }
  inline bool probe(uint64_t key, TTEntry& out) const {
    const uint32_t k32 = (uint32_t)(key >> 32);
    const TTBucket& b = TT_TABLE[key & TT_MASK];
    for (int i = 0; i < 4; ++i) {
      if (b.e[i].key32 == k32 && (b.e[i].bound_pv & 3u)) {
        out = b.e[i];
        return true;
      }
    }
    return false;
  }
  inline void store(uint64_t key, int16_t score, int16_t eval, uint8_t move, int depth, uint8_t bound, bool pv) {
    const uint32_t k32 = (uint32_t)(key >> 32);
    TTBucket& b = TT_TABLE[key & TT_MASK];
    int idx = 0, best_p = 1000000000;
    for (int i = 0; i < 4; ++i) {
      if (b.e[i].key32 == k32 || !(b.e[i].bound_pv & 3u)) { idx = i; break; }
      int age = (uint8_t)(generation - b.e[i].gen);
      int p = (int)b.e[i].depth - age * 4 + ((b.e[i].bound_pv & 3u) == BOUND_EXACT ? 2 : 0);
      if (p < best_p) { best_p = p; idx = i; }
    }
    TTEntry& dst = b.e[idx];
    if (dst.key32 != k32 || move != NO_MOVE) dst.move = move;
    if (dst.key32 != k32 || bound == BOUND_EXACT || depth + 3 >= dst.depth || dst.gen != generation) {
      dst.key32 = k32;
      dst.score = score;
      dst.eval = eval;
      dst.depth = (uint8_t)clamp(depth, 0, 255);
      dst.bound_pv = (uint8_t)(bound | (pv ? 4u : 0u));
      dst.gen = generation;
    }
  }
};

struct Searcher {
  TranspositionTable tt;
  uint8_t cutoff_moves[MAX_PLY][2]{};
  uint8_t reply_move[82]{};
  int16_t history[2][81]{};
  int16_t cont_hist[82][81]{};
  int16_t corr_hist[2][1024]{};
  int16_t eval_stack[MAX_PLY + 4]{};
  int64_t start_us = 0;
  int64_t soft_us = 54000;
  int64_t hard_us = 78000;
  uint64_t nodes = 0;
  int root_depth = 0;
  bool stopped = false;

  void init() {
    tt.init();
    memset(cutoff_moves, NO_MOVE, sizeof(cutoff_moves));
    memset(reply_move, NO_MOVE, sizeof(reply_move));
    memset(history, 0, sizeof(history));
    memset(cont_hist, 0, sizeof(cont_hist));
    memset(corr_hist, 0, sizeof(corr_hist));
  }

  inline bool check_time() {
    if ((nodes & 255ULL) == 0 && now_us() - start_us >= hard_us) stopped = true;
    return stopped;
  }

  static inline int16_t score_to_tt(int sc, int ply) {
    if (sc > SCORE_WIN_BOUND) return (int16_t)(sc + ply);
    if (sc < -SCORE_WIN_BOUND) return (int16_t)(sc - ply);
    return (int16_t)sc;
  }

  static inline int score_from_tt(int sc, int ply) {
    if (sc > SCORE_WIN_BOUND) return sc - ply;
    if (sc < -SCORE_WIN_BOUND) return sc + ply;
    return sc;
  }

  inline int corr_idx(const Position& pos) const {
    uint32_t m = ((uint32_t)pos.macro[0] * 131u) ^ ((uint32_t)pos.macro[1] * 257u) ^ ((uint32_t)pos.macro_draw * 521u) ^ pos.target;
    return (int)(m & 1023u);
  }

  inline int adjust_eval(const Position& pos, int raw) const {
    return clamp(raw + corr_hist[pos.stm][corr_idx(pos)] / 64, -SCORE_WIN_BOUND + 500, SCORE_WIN_BOUND - 500);
  }

  inline void update_corr(const Position& pos, int depth, int diff) {
    int idx = corr_idx(pos);
    int w = min(depth * depth + 1, 64);
    int val = corr_hist[pos.stm][idx];
    int scaled = clamp(diff * 64, -4096, 4096);
    val = (val * (256 - w) + scaled * w) / 256;
    corr_hist[pos.stm][idx] = (int16_t)clamp(val, -4096, 4096);
  }

  inline void update_hist(int16_t& h, int bonus) {
    int v = h + bonus - (h * abs(bonus)) / 16384;
    h = (int16_t)clamp(v, -16384, 16384);
  }

  inline int get_hist(int side, uint8_t prev_mv, uint8_t mv) const {
    return (int)history[side][mv] + (prev_mv < 81 ? (int)cont_hist[prev_mv][mv] : 0);
  }

  void score_moves(const Position& pos, ScoredMove* moves, int count, uint8_t tt_move, int ply, uint8_t prev_mv, uint16_t op_mthr) const {
    const int s = pos.stm, o = s ^ 1;
    const uint16_t my_m = pos.macro[s], cl = pos.closed_macro();
    const uint16_t op_thr_mb = pos.thr_mb[o];
    const uint8_t rm = (prev_mv < 81) ? reply_move[prev_mv] : NO_MOVE;
    for (int i = 0; i < count; ++i) {
      const uint8_t mv = moves[i].mv;
      if (mv == tt_move) { moves[i].sc = 1200000; continue; }
      const uint8_t mb = MV_MB[mv], lc = MV_LC[mv];
      const uint16_t lbit = (uint16_t)(1u << lc);
      const uint16_t mbit = (uint16_t)(1u << mb);
      const uint16_t next_b = pos.boards[s][mb] | lbit;
      const bool wins_local = WIN512[next_b] != 0;
      int sc = 0;
      if (wins_local) {
        if (WIN512[my_m | mbit]) { moves[i].sc = 1500000; continue; }
        sc += 80000 + MACRO_W[mb] * 180;
        if (op_mthr & mbit) sc += 140000;
        if (THREAT_CELLS[my_m | mbit] & ~(cl | mbit) & 0x1FFu) sc += 32000;
      } else {
        if (THREAT_CELLS[pos.boards[o][mb]] & lbit) {
          sc += (op_mthr & mbit) ? 160000 : (44000 + MACRO_W[mb] * 90);
        }
        uint16_t empty_after = (~(next_b | pos.boards[o][mb])) & 0x1FFu;
        uint16_t my_new_thr = THREAT_CELLS[next_b] & empty_after;
        if (my_new_thr) sc += (my_new_thr & (my_new_thr - 1u)) ? 18000 : 4000;
      }
      uint16_t next_cl = cl | (wins_local ? mbit : 0);
      if ((next_cl >> lc) & 1u) sc -= (op_mthr ? 95000 : 34000);
      else if ((op_thr_mb >> lc) & 1u) sc -= ((op_mthr >> lc) & 1u) ? 180000 : 22000;
      if (mv == cutoff_moves[ply][0]) sc += 34000;
      else if (mv == cutoff_moves[ply][1]) sc += 29000;
      else if (mv == rm) sc += 23000;
      moves[i].sc = sc + get_hist(s, prev_mv, mv) + CELL_W[lc] * 60 + MACRO_W[mb] * 12;
    }
  }

  static inline uint8_t pick_move(ScoredMove* moves, int idx, int count) {
    int best = idx;
    int32_t best_sc = moves[idx].sc;
    for (int j = idx + 1; j < count; ++j) {
      if (moves[j].sc > best_sc) { best_sc = moves[j].sc; best = j; }
    }
    if (best != idx) swap(moves[idx], moves[best]);
    return moves[idx].mv;
  }

  int forcing_search(Position& pos, int alpha, int beta, int ply, int fply) {
    ++nodes;
    if (check_time()) return 0;
    int term = pos.terminal_status();
    if (term != 2) return term == 0 ? 0 : (term > 0 ? SCORE_WIN - ply : -SCORE_WIN + ply);
    if (ply >= MAX_PLY - 1 || fply >= 6) return adjust_eval(pos, pos.evaluate());
    const int s = pos.stm;
    const uint16_t my_mthr = pos.macro_threats(s);
    if (my_mthr) {
      uint16_t win_m = my_mthr & pos.thr_mb[s];
      if (pos.target == TARGET_FREE ? (win_m != 0) : (((win_m >> pos.target) & 1u) != 0))
        return SCORE_WIN - ply - 1;
    }
    int static_stand = adjust_eval(pos, pos.evaluate());
    if (static_stand >= beta) return static_stand;
    if (static_stand > alpha) alpha = static_stand;
    if (pos.target == TARGET_FREE) return alpha;
    const uint8_t mb = pos.target;
    if (!((pos.thr_mb[s] >> mb) & 1u)) return alpha;
    if (static_stand + 220 < alpha) return alpha;
    uint16_t empty = (~(pos.boards[0][mb] | pos.boards[1][mb])) & 0x1FFu;
    uint16_t win_cells = THREAT_CELLS[pos.boards[s][mb]] & empty;
    Undo u;
    while (win_cells) {
      int lc = countr_zero((uint32_t)win_cells);
      win_cells &= (uint16_t)(win_cells - 1u);
      pos.make_move((uint8_t)(mb * 9 + lc), u);
      int sc = -forcing_search(pos, -beta, -alpha, ply + 1, fply + 1);
      pos.unmake_move(u);
      if (stopped) return 0;
      if (sc >= beta) return sc;
      if (sc > alpha) alpha = sc;
    }
    return alpha;
  }

  int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool pv_node, bool cut_node, bool allow_pass, uint8_t prev_mv, uint8_t excluded_mv = NO_MOVE) {
    ++nodes;
    if (check_time()) return 0;
    int term = pos.terminal_status();
    if (term != 2) return term == 0 ? 0 : (term > 0 ? SCORE_WIN - ply : -SCORE_WIN + ply);
    if (ply >= MAX_PLY - 1) return adjust_eval(pos, pos.evaluate());
    alpha = max(alpha, -SCORE_WIN + ply);
    beta = min(beta, SCORE_WIN - ply - 1);
    if (alpha >= beta) return alpha;
    const int s = pos.stm, o = s ^ 1;
    const uint16_t my_mthr = pos.macro_threats(s);
    if (my_mthr && excluded_mv == NO_MOVE) {
      uint16_t win_m = my_mthr & pos.thr_mb[s];
      if (pos.target == TARGET_FREE ? (win_m != 0) : (((win_m >> pos.target) & 1u) != 0))
        return SCORE_WIN - ply - 1;
    }
    if (depth <= 0) return forcing_search(pos, alpha, beta, ply, 0);
    const int orig_alpha = alpha;
    TTEntry tte{};
    uint8_t tt_move = NO_MOVE;
    bool tt_hit = (excluded_mv == NO_MOVE) && tt.probe(pos.hash, tte);
    int tt_sc = 0;
    bool tt_pv = pv_node;
    if (tt_hit) {
      tt_move = tte.move;
      tt_sc = score_from_tt(tte.score, ply);
      tt_pv = tt_pv || ((tte.bound_pv & 4u) != 0);
      if (!pv_node && tte.depth >= depth) {
        uint8_t b = tte.bound_pv & 3u;
        if (b == BOUND_EXACT) return tt_sc;
        if (b == BOUND_LOWER && tt_sc >= beta) return tt_sc;
        if (b == BOUND_UPPER && tt_sc <= alpha) return tt_sc;
      }
    } else if (excluded_mv == NO_MOVE && depth >= 4) {
      --depth;
    }
    const int raw_eval = tt_hit ? (int)tte.eval : pos.evaluate();
    int static_eval = adjust_eval(pos, raw_eval);
    if (tt_hit) {
      uint8_t b = tte.bound_pv & 3u;
      if ((b == BOUND_EXACT) || (b == BOUND_LOWER && tt_sc > static_eval) || (b == BOUND_UPPER && tt_sc < static_eval))
        static_eval = tt_sc;
    }
    eval_stack[ply] = (int16_t)static_eval;
    const bool improving = (ply >= 2 && static_eval > eval_stack[ply - 2]);
    const uint16_t op_mthr = pos.macro_threats(o);
    const bool in_macro_danger = (pos.target == TARGET_FREE && op_mthr != 0) || (pos.target < 9 && ((op_mthr >> pos.target) & 1u));
    if (!pv_node && excluded_mv == NO_MOVE && pos.target != TARGET_FREE && abs(beta) < SCORE_WIN_BOUND) {
      if (depth <= 9 && !in_macro_danger) {
        int upper_bound_margin = 58 * depth - (improving ? 28 : 0) + (tt_pv ? 18 : 0);
        if (static_eval - upper_bound_margin >= beta) return (static_eval + beta) / 2;
      }
      if (depth <= 4 && static_eval + 125 * depth + 40 <= alpha) {
        int fsc = forcing_search(pos, alpha, beta, ply, 0);
        if (stopped) return 0;
        if (fsc <= alpha) return fsc;
      }
      if (allow_pass && depth >= 3 && !in_macro_danger && static_eval >= beta) {
        uint8_t prev_t;
        uint64_t prev_h;
        pos.make_pass_move(prev_t, prev_h);
        tt.prefetch(pos.hash);
        int R = 3 + depth / 3 + min(3, (static_eval - beta) / 105);
        int pass_sc = -negamax(pos, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cut_node, false, NO_MOVE);
        pos.unmake_pass_move(prev_t, prev_h);
        if (stopped) return 0;
        if (pass_sc >= beta) {
          if (pass_sc >= SCORE_WIN_BOUND) pass_sc = beta;
          if (depth < 14) return pass_sc;
          int v_sc = negamax(pos, depth - R, beta - 1, beta, ply, false, false, false, prev_mv);
          if (stopped) return 0;
          if (v_sc >= beta) return pass_sc;
        }
      }
      if (depth >= 5 && !in_macro_danger && ((pos.thr_mb[s] >> pos.target) & 1u) && (!tt_hit || tte.depth < depth - 3 || tt_sc >= beta + 135)) {
        int forcing_cut_beta = min(SCORE_WIN_BOUND - 1, beta + 135);
        const uint8_t mb = pos.target;
        uint16_t empty = (~(pos.boards[0][mb] | pos.boards[1][mb])) & 0x1FFu;
        uint16_t win_cells = THREAT_CELLS[pos.boards[s][mb]] & empty;
        Undo pu;
        while (win_cells) {
          int lc = countr_zero((uint32_t)win_cells);
          win_cells &= (uint16_t)(win_cells - 1u);
          uint8_t pmv = (uint8_t)(mb * 9 + lc);
          pos.make_move(pmv, pu);
          tt.prefetch(pos.hash);
          int psc = -forcing_search(pos, -forcing_cut_beta, -forcing_cut_beta + 1, ply + 1, 0);
          if (!stopped && psc >= forcing_cut_beta)
            psc = -negamax(pos, depth - 4, -forcing_cut_beta, -forcing_cut_beta + 1, ply + 1, false, !cut_node, true, pmv);
          pos.unmake_move(pu);
          if (stopped) return 0;
          if (psc >= forcing_cut_beta) return psc;
        }
      }
    }
    int best_score = -SCORE_INF;
    uint8_t best_move = NO_MOVE;
    uint8_t non_forcing[81];
    int non_forcing_cnt = 0;
    int searched = 0;
    Undo u;
    if (tt_move != NO_MOVE && tt_move != excluded_mv && pos.is_legal(tt_move)) {
      const uint8_t mb = MV_MB[tt_move], lc = MV_LC[tt_move];
      const uint16_t lbit = (uint16_t)(1u << lc);
      const uint16_t mbit = (uint16_t)(1u << mb);
      const bool wins_local = WIN512[pos.boards[s][mb] | lbit] != 0;
      const bool blocks_op = (THREAT_CELLS[pos.boards[o][mb]] & lbit) != 0;
      const bool tactical = wins_local || (blocks_op && ((op_mthr & mbit) != 0));
      int ext = 0;
      if (excluded_mv == NO_MOVE && ply > 0 && depth >= 8 && tt_hit &&
        tte.depth >= depth - 3 && (tte.bound_pv & BOUND_LOWER) && abs(tt_sc) < SCORE_WIN_BOUND) {
        int s_beta = max(-SCORE_WIN_BOUND + 1, tt_sc - 2 * depth);
        int s_depth = (depth - 1) / 2;
        int s_sc = negamax(pos, s_depth, s_beta - 1, s_beta, ply, false, cut_node, false, prev_mv, tt_move);
        if (stopped) return 0;
        if (s_sc < s_beta) ext = (!pv_node && s_sc < s_beta - 80 && ply < root_depth * 2) ? 2 : 1;
        else if (s_beta >= beta) return s_beta;
        else if (tt_sc >= beta) ext = -1;
      }
      pos.make_move(tt_move, u);
      tt.prefetch(pos.hash);
      if (ext == 0 && ply < root_depth * 2) {
        if (wins_local && (pos.target == TARGET_FREE || WIN512[pos.macro[s]] || pos.macro_threats(s)))
          ext = 1;
        else if (blocks_op && (op_mthr & mbit))
          ext = 1;
      }
      int score = -negamax(pos, depth - 1 + ext, -beta, -alpha, ply + 1, pv_node, false, true, tt_move);
      pos.unmake_move(u);
      if (stopped) return 0;
      best_score = score;
      best_move = tt_move;
      searched = 1;
      if (score > alpha) {
        alpha = score;
        if (alpha >= beta) {
          if (!tactical) {
            if (cutoff_moves[ply][0] != tt_move) { cutoff_moves[ply][1] = cutoff_moves[ply][0]; cutoff_moves[ply][0] = tt_move; }
            if (prev_mv < 81) reply_move[prev_mv] = tt_move;
            int bonus = min(1800, depth * depth * 12);
            update_hist(history[s][tt_move], bonus);
            if (prev_mv < 81) update_hist(cont_hist[prev_mv][tt_move], bonus);
          }
          tt.store(pos.hash, score_to_tt(best_score, ply), (int16_t)raw_eval, tt_move, depth, BOUND_LOWER, tt_pv);
          if (abs(best_score) < SCORE_WIN_BOUND && best_score > static_eval) update_corr(pos, depth, best_score - raw_eval);
          return best_score;
        }
      }
      if (!tactical) non_forcing[non_forcing_cnt++] = tt_move;
    }
    ScoredMove moves[81];
    const int move_count = pos.gen_moves(moves);
    if (move_count == 0) return 0;
    if (best_move == NO_MOVE) best_move = moves[0].mv;
    score_moves(pos, moves, move_count, tt_move, ply, prev_mv, op_mthr);
    const uint16_t op_thr_mb = pos.thr_mb[o];
    for (int i = 0; i < move_count; ++i) {
      const uint8_t mv = pick_move(moves, i, move_count);
      if (mv == excluded_mv || (searched > 0 && mv == tt_move)) continue;
      const uint8_t mb = MV_MB[mv], lc = MV_LC[mv];
      const uint16_t lbit = (uint16_t)(1u << lc);
      const uint16_t mbit = (uint16_t)(1u << mb);
      const bool wins_local = WIN512[pos.boards[s][mb] | lbit] != 0;
      const bool blocks_op = (THREAT_CELLS[pos.boards[o][mb]] & lbit) != 0;
      const bool tactical = wins_local || (blocks_op && ((op_mthr & mbit) != 0));
      const int h_val = get_hist(s, prev_mv, mv);
      if (!pv_node && !tactical && !blocks_op && best_score > -SCORE_WIN_BOUND) {
        int late_move_lim = 3 + (depth * depth) / (improving ? 1 : 2);
        if (depth <= 6 && searched >= late_move_lim) break;
        if (depth <= 7 && static_eval + 60 * depth + 45 <= alpha) continue;
        if (depth <= 5 && h_val < -1800 * depth) continue;
      }
      const bool gives_free = (((pos.closed_macro() | (wins_local ? mbit : 0)) >> lc) & 1u) != 0;
      const bool sends_to_op_thr = !gives_free && (((op_thr_mb >> lc) & 1u) != 0);
      int ext = (move_count == 1 && ply < root_depth * 2) ? 1 : 0;
      pos.make_move(mv, u);
      tt.prefetch(pos.hash);
      if (ext == 0 && ply < root_depth * 2) {
        if (wins_local && (pos.target == TARGET_FREE || WIN512[pos.macro[s]] || pos.macro_threats(s)))
          ext = 1;
        else if (blocks_op && (op_mthr & mbit))
          ext = 1;
      }
      int new_depth = depth - 1 + ext;
      int score;
      if (searched == 0) {
        score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, pv_node, false, true, mv);
      } else {
        int red = 0;
        if (depth >= 2 && !tactical) {
          red = REDUCTION_TABLE[min(depth, MAX_PLY - 1)][min(searched, 81)];
          if (pv_node || tt_pv) --red;
          if (!improving) ++red;
          if (cut_node) ++red;
          if (blocks_op || mv == cutoff_moves[ply][0] || mv == cutoff_moves[ply][1]) --red;
          if (gives_free) red += 2;
          else if (sends_to_op_thr) ++red;
          red -= clamp(h_val / 3200, -2, 2);
          red = clamp(red, 0, max(0, new_depth - 1));
        }
        score = -negamax(pos, new_depth - red, -alpha - 1, -alpha, ply + 1, false, true, true, mv);
        if (score > alpha && red > 0)
          score = -negamax(pos, new_depth, -alpha - 1, -alpha, ply + 1, false, !cut_node, true, mv);
        if (score > alpha && score < beta)
          score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, pv_node, false, true, mv);
      }
      pos.unmake_move(u);
      if (stopped) return 0;
      ++searched;
      if (score > best_score) {
        best_score = score;
        best_move = mv;
        if (score > alpha) {
          alpha = score;
          if (alpha >= beta) {
            if (!tactical) {
              if (cutoff_moves[ply][0] != mv) { cutoff_moves[ply][1] = cutoff_moves[ply][0]; cutoff_moves[ply][0] = mv; }
              if (prev_mv < 81) reply_move[prev_mv] = mv;
              int bonus = min(1800, depth * depth * 12);
              update_hist(history[s][mv], bonus);
              if (prev_mv < 81) update_hist(cont_hist[prev_mv][mv], bonus);
              for (int q = 0; q < non_forcing_cnt; ++q) {
                update_hist(history[s][non_forcing[q]], -bonus / 2);
                if (prev_mv < 81) update_hist(cont_hist[prev_mv][non_forcing[q]], -bonus / 2);
              }
            }
            break;
          }
        }
      }
      if (!tactical) non_forcing[non_forcing_cnt++] = mv;
    }
    if (excluded_mv == NO_MOVE) {
      uint8_t bound = (best_score <= orig_alpha) ? BOUND_UPPER
              : (best_score >= beta ? BOUND_LOWER : BOUND_EXACT);
      tt.store(pos.hash, score_to_tt(best_score, ply), (int16_t)raw_eval, best_move, depth, bound, tt_pv);
      if (abs(best_score) < SCORE_WIN_BOUND &&
        !((bound == BOUND_LOWER && best_score <= static_eval) || (bound == BOUND_UPPER && best_score >= static_eval))) {
        update_corr(pos, depth, best_score - raw_eval);
      }
    }
    return best_score;
  }

  uint8_t search_root(Position& pos, int64_t turn_start_us, int64_t soft_limit, int64_t hard_limit, int& out_depth, int& out_score) {
    start_us = turn_start_us;
    soft_us = soft_limit;
    hard_us = hard_limit;
    nodes = 0;
    stopped = false;
    tt.new_search();
    for (int s = 0; s < 2; ++s)
      for (int m = 0; m < 81; ++m) history[s][m] >>= 1;
    for (int a = 0; a < 81; ++a)
      for (int b = 0; b < 81; ++b) cont_hist[a][b] >>= 1;
    ScoredMove moves[81];
    const int move_count = pos.gen_moves(moves);
    if (move_count == 0) return 40;
    if (move_count == 1) { out_depth = 0; out_score = 0; return moves[0].mv; }
    Undo u;
    for (int i = 0; i < move_count; ++i) {
      pos.make_move(moves[i].mv, u);
      bool win_now = WIN512[pos.macro[pos.stm ^ 1]] != 0;
      pos.unmake_move(u);
      if (win_now) { out_depth = 1; out_score = SCORE_WIN - 1; return moves[i].mv; }
    }
    const uint16_t op_mthr = pos.macro_threats(pos.stm ^ 1);
    uint8_t best_move = moves[0].mv, prev_best = NO_MOVE;
    int best_score = 0, prev_score = 0, stable_iters = 0;
    out_depth = 0;
    for (int depth = 1; depth <= MAX_PLY - 6; ++depth) {
      if (now_us() - start_us >= hard_us) break;
      root_depth = depth;
      int alpha = -SCORE_INF, beta = SCORE_INF, delta = 18;
      if (depth >= 4 && abs(prev_score) < SCORE_WIN_BOUND) {
        alpha = max(-SCORE_INF, prev_score - delta);
        beta = min(SCORE_INF, prev_score + delta);
      }
      uint8_t iter_best = best_move;
      int iter_score = -SCORE_INF;
      bool completed = false;
      while (true) {
        TTEntry tte{};
        uint8_t tt_mv = tt.probe(pos.hash, tte) ? tte.move : best_move;
        score_moves(pos, moves, move_count, tt_mv, 0, NO_MOVE, op_mthr);
        int cur_alpha = alpha, cur_best_sc = -SCORE_INF;
        uint8_t cur_best_mv = moves[0].mv;
        for (int i = 0; i < move_count; ++i) {
          uint8_t mv = pick_move(moves, i, move_count);
          pos.make_move(mv, u);
          tt.prefetch(pos.hash);
          int sc;
          if (i == 0) {
            sc = -negamax(pos, depth - 1, -beta, -cur_alpha, 1, true, false, true, mv);
          } else {
            int red = (depth >= 6 && i >= 4) ? 1 : 0;
            sc = -negamax(pos, depth - 1 - red, -cur_alpha - 1, -cur_alpha, 1, false, true, true, mv);
            if (sc > cur_alpha && red > 0 && !stopped)
              sc = -negamax(pos, depth - 1, -cur_alpha - 1, -cur_alpha, 1, false, true, true, mv);
            if (sc > cur_alpha && sc < beta && !stopped)
              sc = -negamax(pos, depth - 1, -beta, -cur_alpha, 1, true, false, true, mv);
          }
          pos.unmake_move(u);
          if (stopped) break;
          if (sc > cur_best_sc) {
            cur_best_sc = sc;
            cur_best_mv = mv;
            if (sc > cur_alpha) {
              cur_alpha = sc;
              if (cur_alpha >= beta) break;
            }
          }
        }
        if (stopped) break;
        iter_score = cur_best_sc;
        iter_best = cur_best_mv;
        if (iter_score <= alpha && alpha > -SCORE_INF) {
          beta = (alpha + beta) / 2;
          alpha = max(-SCORE_INF, iter_score - delta);
          delta += delta / 2 + 12;
        } else if (iter_score >= beta && beta < SCORE_INF) {
          beta = min(SCORE_INF, iter_score + delta);
          delta += delta / 2 + 12;
        } else {
          completed = true;
          break;
        }
      }
      if (!completed) break;
      best_move = iter_best;
      best_score = iter_score;
      out_depth = depth;
      out_score = best_score;
      tt.store(pos.hash, score_to_tt(best_score, 0), (int16_t)pos.evaluate(), best_move, depth, BOUND_EXACT, true);
      if (best_move == prev_best) ++stable_iters;
      else stable_iters = 0;
      int score_drop = prev_score - best_score;
      prev_best = best_move;
      prev_score = best_score;
      if (abs(best_score) >= SCORE_WIN_BOUND && depth >= 2) break;
      int64_t eff_soft = soft_us;
      if (stable_iters >= 5 && score_drop < 12) eff_soft = (eff_soft * 70) / 100;
      if (score_drop > 40 || stable_iters == 0) eff_soft = min((hard_us * 90) / 100, (soft_us * 125) / 100);
      if (now_us() - start_us >= eff_soft) break;
    }
    return best_move;
  }
};

struct FastIO {
  char ibuf[4096];
  int ipos = 0, ilen = 0;
  inline int next_char() {
    if (ipos >= ilen) {
      ssize_t n = read(0, ibuf, sizeof(ibuf));
      if (n <= 0) return -1;
      ilen = (int)n;
      ipos = 0;
    }
    return (unsigned char)ibuf[ipos++];
  }
  inline bool read_int(int& out) {
    int c = next_char();
    while (c <= 32) {
      if (c < 0) return false;
      c = next_char();
    }
    int neg = 0;
    if (c == '-') { neg = 1; c = next_char(); }
    int v = 0;
    while (c >= '0' && c <= '9') {
      v = v * 10 + (c - '0');
      c = next_char();
    }
    out = neg ? -v : v;
    return true;
  }
  static inline void write_move(int r, int c) {
    char out[4] = {(char)('0' + r), ' ', (char)('0' + c), '\n'};
    ssize_t _ = write(1, out, 4);
    (void)_;
  }
};

static inline uint8_t rc_to_mv(int r, int c) {
  return (uint8_t)(((r / 3) * 3 + (c / 3)) * 9 + ((r % 3) * 3 + (c % 3)));
}

static inline void mv_to_rc(uint8_t mv, int& r, int& c) {
  int mb = MV_MB[mv], lc = MV_LC[mv];
  r = (mb / 3) * 3 + (lc / 3);
  c = (mb % 3) * 3 + (lc % 3);
}

static Searcher SEARCHER;

int main() {
  FastIO io;
  bool initialized = false;
  Position pos;
  int turn = 0;
  uint8_t valid_moves[81];
  while (true) {
    int opp_r = -1, opp_c = -1;
    if (!io.read_int(opp_r) || !io.read_int(opp_c)) break;
    int64_t turn_start = now_us();
    int valid_count = 0;
    if (!io.read_int(valid_count)) break;
    for (int i = 0; i < valid_count; ++i) {
      int r = 0, c = 0;
      io.read_int(r);
      io.read_int(c);
      valid_moves[i] = rc_to_mv(r, c);
    }
    if (!initialized) {
      init_tables();
      NET.load_from_z85(NN3U_Z85);
      SEARCHER.init();
      pos.reset();
      initialized = true;
    }
    if (opp_r >= 0 && opp_c >= 0) {
      Undo u;
      pos.make_move(rc_to_mv(opp_r, opp_c), u);
      pos.sync_acc();
      if (NET.loaded) {
        memcpy(pos.acc_stack[0].v[0], pos.acc_stack[pos.acc_ply].v[0], (size_t)NET.ft_dim * 2u);
        memcpy(pos.acc_stack[0].v[1], pos.acc_stack[pos.acc_ply].v[1], (size_t)NET.ft_dim * 2u);
      }
      pos.acc_ply = 0;
      pos.acc_dirty[0] = 0;
    }
    uint8_t chosen = valid_count > 0 ? valid_moves[0] : 40;
    int depth = 0, score = 0;
    if (turn == 0 && opp_r == -1 && opp_c == -1) {
      chosen = rc_to_mv(4, 4);
      Undo u_open;
      pos.make_move(chosen, u_open);
      int d_warm = 0, sc_warm = 0;
      SEARCHER.search_root(pos, turn_start, 450000, 650000, d_warm, sc_warm);
      pos.unmake_move(u_open);
      depth = d_warm;
      score = -sc_warm;
    } else {
      int64_t soft_us = (turn == 0) ? 520000 : 54000;
      int64_t hard_us = (turn == 0) ? 720000 : 78000;
      chosen = SEARCHER.search_root(pos, turn_start, soft_us, hard_us, depth, score);
    }
    if (valid_count > 0) {
      bool ok = false;
      for (int i = 0; i < valid_count; ++i) if (valid_moves[i] == chosen) { ok = true; break; }
      if (!ok) chosen = valid_moves[0];
    }
    Undo u_self;
    pos.make_move(chosen, u_self);
    pos.sync_acc();
    if (NET.loaded) {
      memcpy(pos.acc_stack[0].v[0], pos.acc_stack[pos.acc_ply].v[0], (size_t)NET.ft_dim * 2u);
      memcpy(pos.acc_stack[0].v[1], pos.acc_stack[pos.acc_ply].v[1], (size_t)NET.ft_dim * 2u);
    }
    pos.acc_ply = 0;
    pos.acc_dirty[0] = 0;
    int out_r = 4, out_c = 4;
    mv_to_rc(chosen, out_r, out_c);
    FastIO::write_move(out_r, out_c);
    ++turn;
  }
  return 0;
}
