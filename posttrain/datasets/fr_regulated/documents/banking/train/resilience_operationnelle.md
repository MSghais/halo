# Résilience opérationnelle numérique — Banque Rivage (fictif)

Manuel d'entraînement. Procédure interne de gestion des risques informatiques, distincte de la lutte contre le blanchiment.
Organisation fictive. Aucune donnée personnelle réelle.

## RIVAGE-DORA-§1 — Cadre de gestion du risque informatique

La banque tient un cadre de gestion du risque lié aux technologies de l'information approuvé par l'organe de direction. Ce cadre est revu au moins une fois par an et après chaque incident majeur. Le responsable de la sécurité des systèmes d'information en assure le suivi.

## RIVAGE-DORA-§2 — Inventaire des actifs informatiques

Chaque application, serveur et flux supportant une fonction critique figure à l'inventaire avec son propriétaire désigné. L'inventaire est mis à jour dans les dix jours ouvrés de toute mise en production. Un actif absent de l'inventaire ne peut pas être raccordé au réseau de production.

## RIVAGE-DORA-§3 — Détection des incidents

Les événements de sécurité sont surveillés en continu par le centre de supervision, vingt-quatre heures sur vingt-quatre. Un événement anormal est qualifié en incident par l'opérateur de permanence dans l'heure. L'heure de détection est consignée, car elle fait courir les délais de notification.

## RIVAGE-DORA-§4 — Classification des incidents

Un incident est classé majeur lorsqu'il atteint les seuils de clients touchés, de durée, de pertes de données ou d'impact financier définis par la grille interne. La classification est faite dans les quatre heures suivant la qualification de l'incident. Le responsable de la sécurité valide le classement, l'opérateur ne le décide pas seul.

## RIVAGE-DORA-§5 — Notification initiale

Un incident majeur fait l'objet d'une notification initiale à l'autorité de contrôle dans les quatre heures suivant sa classification, et au plus tard vingt-quatre heures après sa détection. La notification indique la nature de l'incident, les services touchés et les premières mesures. Elle est signée par le responsable de la sécurité ou son suppléant.

## RIVAGE-DORA-§6 — Rapport intermédiaire

Un rapport intermédiaire est transmis dans les soixante-douze heures suivant la notification initiale. Il est mis à jour à chaque évolution significative ou lors du rétablissement des services. Le rapport précise les causes connues et l'estimation des impacts.

## RIVAGE-DORA-§7 — Rapport final

Le rapport final est transmis dans un délai d'un mois après le rapport intermédiaire. Il décrit la cause racine, les mesures correctives et le coût total de l'incident. L'organe de direction en reçoit copie avant sa transmission.

## RIVAGE-DORA-§8 — Information des clients

Lorsqu'un incident majeur affecte les intérêts financiers des clients, ceux-ci sont informés sans retard injustifié des mesures prises. Le message est validé par la communication et la conformité avant diffusion. Il ne contient aucun détail technique susceptible de faciliter une attaque.

## RIVAGE-DORA-§9 — Plan de continuité d'activité

Chaque fonction critique dispose d'un plan de continuité fixant une durée maximale d'interruption de quatre heures. Le plan désigne un site de repli et les équipes mobilisables. Il est testé au moins une fois par an.

## RIVAGE-DORA-§10 — Sauvegardes

Les données des fonctions critiques sont sauvegardées au moins une fois par jour sur un site physiquement séparé. Une restauration complète est testée chaque trimestre sur un échantillon de systèmes. Une sauvegarde non vérifiée depuis plus de quatre-vingt-dix jours est signalée comme anomalie.

## RIVAGE-DORA-§11 — Gestion des correctifs

Un correctif de sécurité critique est appliqué aux systèmes exposés dans les sept jours suivant sa publication. Les autres correctifs sont appliqués dans un délai de trente jours. Une dérogation est accordée par écrit par le responsable de la sécurité et ne dépasse pas trois mois.

## RIVAGE-DORA-§12 — Gestion des accès

Les droits d'accès aux systèmes critiques sont attribués selon le principe du moindre privilège et revus tous les six mois. Les accès d'un collaborateur qui quitte la banque sont supprimés le jour de son départ. Les comptes à privilèges utilisent une authentification forte.

## RIVAGE-DORA-§13 — Tests de résilience

Un programme de tests de résilience couvre chaque année les vulnérabilités, les scénarios de reprise et les tests de performance. Les faiblesses identifiées sont classées et corrigées selon un calendrier validé. Les résultats sont présentés à l'organe de direction.

## RIVAGE-DORA-§14 — Tests d'intrusion fondés sur la menace

Un test d'intrusion fondé sur la menace est conduit au moins tous les trois ans sur les fonctions critiques en production. Les testeurs externes sont certifiés et indépendants des équipes testées. Le périmètre et le calendrier sont communiqués à l'autorité de contrôle avant le test.

## RIVAGE-DORA-§15 — Registre des prestataires tiers

La banque tient un registre de tous les accords contractuels de services informatiques conclus avec des prestataires tiers. Le registre identifie ceux qui soutiennent une fonction critique. Il est mis à jour dans les trente jours de toute signature ou résiliation.

## RIVAGE-DORA-§16 — Clauses contractuelles obligatoires

Tout contrat avec un prestataire soutenant une fonction critique prévoit la localisation des données, les niveaux de service, le droit d'audit et les modalités de sortie. Le contrat oblige le prestataire à signaler tout incident le concernant sans délai. Aucun contrat de ce type n'est signé sans revue de la conformité.

## RIVAGE-DORA-§17 — Stratégie de sortie

Une stratégie de sortie documentée existe pour chaque prestataire soutenant une fonction critique. Elle prévoit une période de transition d'au moins six mois et un prestataire alternatif identifié. La stratégie est testée sur papier tous les deux ans.

## RIVAGE-DORA-§18 — Sous-traitance en chaîne

Un prestataire critique ne peut sous-traiter une partie du service qu'avec l'accord écrit préalable de la banque. Le sous-traitant est soumis aux mêmes obligations de sécurité et d'audit. La banque peut s'opposer à un nouveau sous-traitant dans un délai de trente jours.

## RIVAGE-DORA-§19 — Partage d'informations sur les menaces

La banque peut participer à des dispositifs de partage d'informations sur les cybermenaces avec d'autres établissements financiers. Les informations partagées ne contiennent aucune donnée personnelle de client. La participation est notifiée à l'autorité de contrôle.

## RIVAGE-DORA-§20 — Formation à la sécurité numérique

Chaque collaborateur suit une sensibilisation à la sécurité numérique à son arrivée puis chaque année. Les membres de l'organe de direction suivent une formation spécifique au moins tous les deux ans. Un exercice d'hameçonnage simulé est mené deux fois par an.
