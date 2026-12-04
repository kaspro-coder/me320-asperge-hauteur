/*
  ME-320 – Robot récolteur d'asperges
  Réception de la longueur mesurée par la webcam (Mac, Python) + couleur (LED/LDR)
  -> commande de la pince.

  Broches : LED couleur = 7, LDR = A0, servo pince = 11, servo bras = 12.

  Message reçu du Mac (une ligne par asperge, envoyée UNE fois par passage) :
      L,<id>,<longueur en dixièmes de mm>,<etat>\n
      ex.  L,3,826,OK      -> asperge n°3, 82.6 mm, longueur > 80 mm certaine
           L,3,801,COURT   -> 80.1 mm, longueur <= 80 mm : on laisse
           L,3,-1,INC      -> mesure absente ou ambiguë : on laisse
  Réponse de l'Arduino :  ACK,<id>,<decision>   (decision = RECOLTE ou LAISSE ...)

  Ce sketch est complet et testable seul. Si vous avez déjà un sketch, copiez-y
  uniquement le bloc "BLOC D'INTÉGRATION WEBCAM" et les 3 lignes marquées [INTEG]
  dans setup()/loop(), puis remplacez couleurOK() et sequenceRecolte() par vos
  fonctions existantes.
*/
#include <Servo.h>

const byte PIN_LED  = 7;
const byte PIN_LDR  = A0;
const byte PIN_PINCE = 11;
const byte PIN_BRAS  = 12;

Servo pince;
Servo bras;

// ---- angles : À REMPLACER par ceux de votre séquence existante ----
const int PINCE_OUVERTE = 90;
const int PINCE_FERMEE  = 20;
const int BRAS_HAUT     = 30;
const int BRAS_BAS      = 120;

// =====================================================================
// ===== BLOC D'INTÉGRATION WEBCAM — début ==============================
// =====================================================================
const long SEUIL_LONGUEUR_DIXMM = 800;        // récolte si longueur STRICTEMENT > 80.0 mm
const unsigned long VALIDITE_MESURE_MS = 5000; // une mesure plus vieille est ignorée

char tamponSerie[32];
byte nTampon = 0;

bool mesureRecue = false;     // une nouvelle mesure attend d'être utilisée
int  idMesure = -1;
long longueurDixMm = -1;
char etatMesure = 'I';        // 'O' = OK, 'C' = COURT, 'I' = incertain / absent
unsigned long tMesure = 0;

void traiterLigneWebcam(char *ligne) {
  int id;
  long dix;
  char etat[8];
  if (ligne[0] != 'L' || ligne[1] != ',') return;          // pas pour nous
  if (sscanf(ligne, "L,%d,%ld,%7s", &id, &dix, etat) != 3) {
    Serial.println(F("ERR,format"));
    return;
  }
  idMesure = id;
  longueurDixMm = dix;
  if (strcmp(etat, "OK") == 0)         etatMesure = 'O';
  else if (strcmp(etat, "COURT") == 0) etatMesure = 'C';
  else                                 etatMesure = 'I';
  tMesure = millis();
  mesureRecue = true;
}

// À appeler à chaque tour de loop() : ne bloque jamais.
void lireSerieWebcam() {
  while (Serial.available() > 0) {
    char ch = Serial.read();
    if (ch == '\n') {
      tamponSerie[nTampon] = '\0';
      traiterLigneWebcam(tamponSerie);
      nTampon = 0;
    } else if (ch != '\r') {
      if (nTampon < sizeof(tamponSerie) - 1) tamponSerie[nTampon++] = ch;
      else nTampon = 0;                                      // ligne trop longue : on jette
    }
  }
}

// Vrai seulement pour une mesure récente, certaine et > 80.0 mm.
bool longueurValidee() {
  return mesureRecue
         && etatMesure == 'O'
         && longueurDixMm > SEUIL_LONGUEUR_DIXMM
         && (millis() - tMesure) < VALIDITE_MESURE_MS;
}

// La mesure ne sert qu'une fois (une seule récolte par cycle).
void consommerMesure() {
  mesureRecue = false;
  etatMesure = 'I';
  longueurDixMm = -1;
}
// =====================================================================
// ===== BLOC D'INTÉGRATION WEBCAM — fin ================================
// =====================================================================

// ---- Couleur : À REMPLACER par votre fonction existante -------------
// Exemple : LED allumée, moyenne de 10 lectures de la LDR, comparaison à une plage.
const int LDR_MIN_OK = 300;   // à régler avec vos essais
const int LDR_MAX_OK = 700;

bool couleurOK() {
  digitalWrite(PIN_LED, HIGH);
  delay(50);
  long somme = 0;
  for (int i = 0; i < 10; i++) { somme += analogRead(PIN_LDR); delay(5); }
  digitalWrite(PIN_LED, LOW);
  int v = somme / 10;
  Serial.print(F("LDR,")); Serial.println(v);
  return v >= LDR_MIN_OK && v <= LDR_MAX_OK;
}

// ---- Séquence bras + pince : À REMPLACER par votre séquence existante
void sequenceRecolte() {
  pince.write(PINCE_OUVERTE); delay(300);
  bras.write(BRAS_BAS);       delay(800);
  pince.write(PINCE_FERMEE);  delay(500);
  bras.write(BRAS_HAUT);      delay(800);
  // ... dépôt de l'asperge selon votre montage ...
  pince.write(PINCE_OUVERTE); delay(300);
}

void setup() {
  Serial.begin(9600);                 // [INTEG] même vitesse que "baud" dans config_asperge.json
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_LED, LOW);
  pince.attach(PIN_PINCE);
  bras.attach(PIN_BRAS);
  pince.write(PINCE_OUVERTE);         // sécurité : pince ouverte au démarrage
  bras.write(BRAS_HAUT);
  Serial.println(F("PRET"));
}

void loop() {
  lireSerieWebcam();                  // [INTEG]

  if (mesureRecue) {                  // [INTEG] le chariot vient de s'arrêter devant une asperge
    bool okLongueur = longueurValidee();
    bool okCouleur  = okLongueur ? couleurOK() : false;   // couleur lue seulement si utile

    Serial.print(F("ACK,")); Serial.print(idMesure); Serial.print(',');
    if (okLongueur && okCouleur) {
      Serial.println(F("RECOLTE"));
      sequenceRecolte();
    } else {
      pince.write(PINCE_OUVERTE);     // absente, ambiguë, trop courte ou mauvaise couleur
      if (!okLongueur) Serial.println(etatMesure == 'C' ? F("LAISSE_COURTE") : F("LAISSE_INCERTAIN"));
      else             Serial.println(F("LAISSE_COULEUR"));
    }
    consommerMesure();
    while (Serial.available() > 0) Serial.read();   // ignore ce qui est arrivé pendant la séquence
    nTampon = 0;
  }

  // ... le reste de votre loop() existante ...
}
