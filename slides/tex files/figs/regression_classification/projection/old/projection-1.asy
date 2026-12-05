if(!settings.multipleView) settings.batchView=false;
settings.tex="pdflatex";
defaultfilename="projection-1";
if(settings.render < 0) settings.render=4;
settings.outformat="";
settings.inlineimage=true;
settings.embed=true;
settings.toolbar=false;
viewportmargin=(2,2);

import three;
import graph3;
import geometry;
size(12cm,0);
currentprojection=obliqueX;
currentlight=light(white,(2,2,2),(2,-2,-2));

//~~~DRAW RIGHT ANGLE MARK FOR (MA,MB) IN 3D~~
void drawrightangle(picture pic=currentpicture,
triple M, triple A, triple B,
real radius=0,
pen p=currentpen,
pen fillpen=nullpen,
projection P=currentprojection)
{
p=linejoin(0)+linecap(0)+p;
if (radius==0) radius=arrowfactor*sqrt(2);
transform3 T=shift(-M);
triple OA=radius/sqrt(2)*unit(T*A),
OB=radius/sqrt(2)*unit(T*B),
OC=OA+OB;
path3 _p=OA--OC--OB;
picture pic_;
draw(pic_, _p, p=p);
if (fillpen!=nullpen) draw(pic_, surface(O--_p--cycle), fillpen);
add(pic,pic_,M);
}


//~~~~~~~~~ DEFINITIONS ~~~~~~~~~
// specify 3 points x1, x2 and x3.
triple x1=(10,0,0),
x2=(0,10,3),
x3=(0,0,0);
//define the plane containing x1, x2 and x3 in the interior
path3 pl1=plane(x1-x3,x2-x3,x3);
// specify the point x4 to be projected onto the plane
triple x4=(7.5,7,7);
transform3 proj=planeproject(pl1);
triple Px4=proj*x4;
triple z1=(8,2,.6);
triple z2=(3,8,2.4);

//~~~~~~~~~ DRAWINGS ~~~~~~~~~
limits((0,0,0),(15,12,7));
xaxis3(black, Arrow3);
yaxis3(black ,Arrow3);
zaxis3(black,Arrow3);
draw(surface(pl1),palered);
draw("$y$",x4,NW);
draw("$y_{OLS}$",Px4 +(0,0,0.2),NE);
dot(Px4);
draw(x4--Px4,dashed);
draw(x3--Px4,dashed);
draw(x3--z1,black,Arrow3,PenMargin3);
draw(x3--z2,black,Arrow3,PenMargin3);
draw(x3--x4,black,Arrow3,PenMargin3);
draw ("$X_{1:}$", z1+(0,0.4,0.7), E);
draw ("$X_{2:}$", z2,N);
drawrightangle(Px4,x4,x3);

