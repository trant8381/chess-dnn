#pragma once
#include "tests/test_util.h"

#include <iostream>
#include <sstream>
#include <fstream>
#include <unordered_set>
#include <numeric>
#include <map>
#include <thread>
#include <deque>
using namespace std;
inline torch::Device gpu(torch::kCUDA,0);
struct Puzzle {
 int depth;
 string id;
 Position before;
 vector<Move> line;
};
inline Position after(Position p,Move m){if(p.turn()==WHITE)p.play<WHITE>(m);else p.play<BLACK>(m);return p;}
inline bool mate(const Position &p){return isTerminal(p)&&terminalValue(p)==-1;}
inline vector<Puzzle> readData(string file) {
 ifstream f(file+".txt"); REQUIRE(f.good());string s;
 vector<Puzzle> data;
 while(getline(f,s)){
  istringstream in(s);int d;string id,a,b,c,e,g,h,u;
  in>>d>>id>>a>>b>>c>>e>>g>>h;Position p(a+" "+b+" "+c+" "+e+" "+g+" "+h);
  Puzzle pu{d,id,p,{}};
  while(in>>u){bool ok=false; for(auto m:createMovelistVec(p))if(testutil::uci(m)==u){pu.line.push_back(m);p=after(p,m);ok=true;break;} if(!ok)cerr<<id<<" "<<u<<endl;REQUIRE(ok);}
  REQUIRE(mate(p));REQUIRE(int(pu.line.size())==d*2);data.push_back(pu);
 }
 return data;
}
