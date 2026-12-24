#include "heldout.h"
// Verify both the published continuation and all legal replies. Each position
// is searched fresh, with its true history. No puzzle moves go into selection.
int main(int argc,char**argv){
  REQUIRE(argc >= 2);
  const string input = argv[1];
  const bool random = input.starts_with("random:");
  if (random) torch::manual_seed(stoi(input.substr(7)));
  Predictor net(gpu);
  if (!random) net.loadCheckpoint(input);
  auto test=readData("test");
  const float c = argc > 2 ? stof(argv[2]) : 1.5f;
  const float temp = argc > 3 ? stof(argv[3]) : 1.f;
  int budget=argc>4?stoi(argv[4]):400;
  cout<<"id,depth,root_correct,listed_line,all_replies,reply_count,initial_prior,top1,root_visits,root_value"<<endl;
  atomic<int> index{0};vector<jthread> workers;mutex mu;
  for(int t=0;t<16;t++)workers.emplace_back([&]{
    torch::NoGradGuard guard;
    for(size_t i;(i=index.fetch_add(1))<test.size();){
      const auto &p=test[i];Node parent(nullptr,{},p.before);Node root(&parent,{},after(p.before,p.line[0]));
      GlobalData g(gpu,&net);g.simulations=budget;g.cPuct=c;g.priorTemperature=temp;
      auto *choice=getNextMove(&root,0,g);REQUIRE(choice);
      auto correct=[&](Node *c){return p.depth==1?mate(c->board()):c->moveFromParent==p.line[1];};
      float peak=0,prior=0;for(auto *c:root.children){peak=max(peak,c->policyEval);if(correct(c))prior=max(prior,c->policyEval);}
      bool hit=correct(choice),listed=hit,all=hit;int replies=0;
      if(hit && p.depth==2){
        listed=false;
        for(auto m:createMovelistVec(choice->board())){
          Node reply(choice,{},after(choice->board(),m));++replies;
          GlobalData last(gpu,&net);last.simulations=budget;last.cPuct=c;last.priorTemperature=temp;
          Node *finish=getNextMove(&reply,0,last);
          bool checkmate=finish&&mate(finish->board());
          if(m==p.line[2])listed=checkmate;
          all &=checkmate;
        }
        REQUIRE(replies>0);
      }
      lock_guard lk(mu);cout<<p.id<<','<<p.depth<<','<<hit<<','<<listed<<','<<all<<','<<replies<<','<<prior<<','<<(peak==prior)<<','<<root.visitCount<<','<<root.valueEval<<'\n';
    }
  });
}
